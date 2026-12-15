# Pretrained models

[API guide](README.md)

The `homura-models` crate exposes the `homura_models` Rust import path. It provides ResNet
models and the configuration and checkpoint loading APIs used with Hugging Face repositories.

| Section | API covered |
| --- | --- |
| Local and cached repositories | `hub::Repo::local`, `hub::Repo::cached`, `hub::Revision`, and `hub::WeightFormat`. |
| Model configuration | `pretrained::PretrainedConfig` and `resnet::ResNetConfig`. |
| Loading weights | `pretrained::FromPretrained`, `PretrainedOptions`, and `PretrainedReport`. |
| Running ResNet | `resnet::ResNetModel`, `ResNetModelOutput`, and `ResNetForImageClassification`. |

For a model loading example and crate-specific setup, see the
[homura-models README](../homura-models/README.md).
