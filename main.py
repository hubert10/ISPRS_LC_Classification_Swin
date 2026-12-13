"""
Good explanation: https://www.youtube.com/watch?v=qUSPbHE3OeU

The Swin Transformer is a recently proposed architecture for visual recognition tasks,
such as image classification and object detection. It builds upon the success of the 
Transformer model in natural language processing and adapts it to the domain of 
computer vision. The Swin Transformer introduces several key innovations that 
improve its efficiency and scalability while maintaining competitive performance.

At its core, the Swin Transformer follows the general structure of the original
Transformer model. It consists of an encoder-decoder architecture, where the
encoder processes input data and extracts meaningful representations, while 
the decoder generates predictions based on these representations. However, 
unlike the original Transformer, which operates on sequences of tokens, the 
Swin Transformer operates on image patches.

The first major innovation introduced by the Swin Transformer is the concept 
of hierarchical feature extraction. Instead of processing the entire image at once,
it divides it into non-overlapping patches. Each patch is then treated as a separate
token and processed independently by the transformer layers. This approach allows
for parallelization and reduces computational complexity compared to traditional
convolutional neural networks (CNNs).

To capture long-range dependencies between patches, the Swin Transformer employs a 
shifted window mechanism. In each transformer layer, patches are divided into 
non-overlapping groups called windows. Within each window, self-attention is 
applied to capture interactions between patches. By shifting the windows in a 
zigzag pattern across different layers, the model can effectively capture global 
context information while maintaining computational efficiency.

Another key aspect of the Swin Transformer is its use of a multi-scale architecture. 
It incorporates multiple stages with different resolutions to capture information at 
various levels of detail. The lower-resolution stages process larger patches and 
capture global context, while higher-resolution stages focus on fine-grained details. 
This multi-scale approach helps improve both efficiency and performance by allowing the model to reason at different levels of abstraction.

Furthermore, to enhance information flow across different layers, the Swin Transformer
introduces a hierarchical transformer design. Instead of directly connecting all layers,
it groups them into stages and connects them in a hierarchical manner. This design 
enables efficient information exchange between layers and facilitates the propagation
of information across different scales.

In addition to these architectural innovations, the Swin Transformer also incorporates
other techniques commonly used in computer vision models. For example, it includes 
layer normalization and residual connections to stabilize training and improve 
gradient flow. It also utilizes a feed-forward network within each transformer 
layer to introduce non-linearity and increase model capacity.

Overall, the Swin Transformer combines the strengths of both CNNs and Transformers
to achieve state-of-the-art performance on various visual recognition tasks. 
Its hierarchical feature extraction, shifted window mechanism, multi-scale 
architecture, and hierarchical transformer design contribute to its efficiency 
and scalability while maintaining competitive accuracy.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist

from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.callbacks.progress.tqdm_progress import TQDMProgressBar
from pytorch_lightning import Trainer, seed_everything
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
from pytorch_lightning.strategies import DDPStrategy


try:
    from pytorch_lightning.utilities.distributed import rank_zero_only
except ImportError:
    from pytorch_lightning.utilities.rank_zero import rank_zero_only
from PIL import Image

import albumentations as A

from src.models.txt_model import TimeTextureFlair
from src.data.datamodule import DataModule
from src.models.task_module import SegmentationTask

from src.utils.utils_prints import (
    print_config,
    print_recap,
    print_metrics,
    print_inference_time, 
    print_iou_metrics, 
    print_f1_metrics, 
    print_overall_accuracy
)

from src.utils.utils_dataset import read_config
from src.data.load_data import load_data
from src.prediction_writer import PredictionWriter
from src.metrics import generate_miou, generate_mf1s

# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# Switch to CPU when GPU is not available.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

import warnings

warnings.filterwarnings("ignore", ".*does not have many workers.*")

argParser = argparse.ArgumentParser()
argParser.add_argument("--config_file", help="Path to the .yml config file")


def main(config):
    seed_everything(2022, workers=True)
    out_dir = Path(config["outputs"]["out_folder"], config["outputs"]["out_model_name"])
    out_dir.mkdir(parents=True, exist_ok=True)

    d_train, d_val, d_test = load_data(config)
    print_recap(config, d_train, d_val, d_test)

    # Augmentation
    if config["use_augmentation"] == True:
        transform_set = A.Compose(
            [A.VerticalFlip(p=0.5), A.HorizontalFlip(p=0.5), A.RandomRotate90(p=0.5)]
        )
    else:
        transform_set = None

    # Dataset definition
    data_module = DataModule(
        dict_train=d_train,
        dict_val=d_val,
        dict_test=d_test,
        config=config,
        drop_last=True,
        augmentation_set=transform_set,
    )

    model = TimeTextureFlair(config)
    _ = model.to(device)
    
    # @rank_zero_only
    # def track_model():
    #    print(model)
    # track_model()

    # Optimizer and Loss
    if config["optim"] == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=float(config["lr"]))  # weight_decay=self.C.wdec,
    
    elif config["optim"] == "ADAMW":
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]))

    elif config["optim"] == "ADAM":
        optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]), betas=(float(config["beta_1"]), float(config["beta_2"])), weight_decay=float(config["w_dec"]))

    else:
        print("no implemented optimizer chosen!")
    # Reduce learning rate when a metric has stopped improving. 
    # Models often benefit from reducing the learning rate by a factor
    # of 2-10 once learning stagnates. This scheduler reads a metrics
    # quantity and if no improvement is seen for a ‘patience’ number 
    # of epochs, the learning rate is reduced.
    
    if config["scheduler"] == "StepLR":
        scheduler = StepLR(optimizer=optimizer, 
                           step_size=10, # every 10 epochs, the learning rate is reduced by 7% of its value
                           gamma=0.7
                           )
    elif config["scheduler"] == "ReduceLROnPlateau":
        scheduler = ReduceLROnPlateau(
            optimizer=optimizer,
            mode="min",
            factor=0.5,
            patience=10,
            cooldown=4,
            min_lr=1e-7,
        )

    with torch.no_grad():
        weights_aer = torch.FloatTensor(
            np.array(list(config["weights_aerial_satellite"].values()))[:, 0]
        )
        weights_sat = torch.FloatTensor(
            np.array(list(config["weights_aerial_satellite"].values()))[:, 1]
        )
    criterion_vhr = nn.CrossEntropyLoss(weight=weights_aer.to(device))
    criterion_hr = nn.CrossEntropyLoss(weight=weights_sat.to(device))

    seg_module = SegmentationTask(
        model=model,
        num_classes=config["num_classes"],
        criterion=nn.ModuleList([criterion_vhr, criterion_hr]),
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
    )

    # Callbacks

    ckpt_callback = ModelCheckpoint(
        monitor="val_loss",
        dirpath=os.path.join(out_dir, "checkpoints"),
        filename="ckpt-{epoch:02d}-{val_loss:.2f}"
        + "_"
        + config["outputs"]["out_model_name"],
        save_top_k=1,
        mode="min",
        save_last=True,
        # save_weights_only=True,  # can be changed accordingly
    )

    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        min_delta=0.00,
        patience=30,  # if no improvement after 30 epoch, stop learning.
        mode="min",
    )

    prog_rate = TQDMProgressBar(refresh_rate=config["progress_rate"])

    callbacks = [
        ckpt_callback,
        early_stop_callback,
        prog_rate,
    ]

    # Logger

    logger = TensorBoardLogger(
        save_dir=out_dir,
        name=Path(
            "tensorboard_logs" + "_" + config["outputs"]["out_model_name"]
        ).as_posix(),
    )

    loggers = [logger]

    # Define trainer and run
    
    trainer = Trainer(
        detect_anomaly=True,
        accelerator=config["accelerator"],
        devices=config["gpus_per_node"],
        strategy=config["strategy"],
        # strategy=DDPStrategy(find_unused_parameters=True),
        num_nodes=config["num_nodes"],
        max_epochs=config["num_epochs"],
        log_every_n_steps=100,  # 50 default used by the Trainer
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=loggers,
        enable_progress_bar=config["enable_progress_bar"],
    )

    # if config["resume"]:
    #     ckpt_path = Path(config["outputs"]["out_folder"], config["outputs"]["out_model_name"], "checkpoints/last.ckpt")
    #     trainer.fit(seg_module, datamodule=data_module, ckpt_path=ckpt_path)
    # else:
    #     trainer.fit(seg_module, datamodule=data_module)

    # # # Check metrics on validation set

    # trainer.validate(seg_module, datamodule=data_module)

    # Predict
    writer_callback = PredictionWriter(
        output_dir=os.path.join(
            out_dir, "predictions" + "_" + config["outputs"]["out_model_name"]
        ),
        write_interval="batch",
    )

    # Predict Trainer
    trainer = Trainer(
        accelerator=config["accelerator"],
        devices=config["gpus_per_node"],
        strategy=config["strategy"],
        num_nodes=config["num_nodes"],
        callbacks=[writer_callback],
        enable_progress_bar=config["enable_progress_bar"],
    )

    # Enable time measurement

    def get_best_model(model_path):
        for file in os.listdir(model_path):
            if file.startswith("ckpt"):
                return file
        # return None

    model_path = Path(
        config["outputs"]["out_folder"],
        config["outputs"]["out_model_name"],
        "checkpoints",
    )

    ckpt_path = os.path.join(model_path, get_best_model(model_path))
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )

    starter.record()
    
    trainer.predict(
        seg_module,
        datamodule=data_module,
        return_predictions=False,
        ckpt_path=ckpt_path,
    )

    ender.record()
    torch.cuda.synchronize()

    inference_time_seconds = starter.elapsed_time(ender) / 1000.0
    print_inference_time(inference_time_seconds, config)

    @rank_zero_only
    def print_finish():
        print("--  [FINISHED.]  --", f"output dir : {out_dir}", sep="\n")

    print_finish()

    # # Compute mIoU over the predictions - not done here as the test labels are not available, but if needed, you can use the generate_miou function from metrics.py

    # truth_msk = config['data']['path_labels_test']
    # pred_msk  = os.path.join(out_dir, "predictions"+"_"+config["outputs"]["out_model_name"])

    # mIou, ious = generate_miou(config, truth_msk, pred_msk)
    # mf1, f1s, oa = generate_mf1s(truth_msk, pred_msk)

    # print_iou_metrics(mIou, ious)
    # print_f1_metrics(mf1, f1s)
    # print_overall_accuracy(oa)

if __name__ == "__main__":
    args = argParser.parse_args()

    config = read_config(args.config_file)

    assert config["num_classes"] == config["out_conv"][-1]

    print_config(config)
    main(config)
