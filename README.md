# FreDformer
:triangular_flag_on_post: The repo is the official implementation for the paper: **FreDformer: Robust Multivariate Time Series Forecasting via Variate-Specif icModeling and Frequency Differential Enhancement.** 

Key codes:

- For the architecture design of MambaTS, please refer primarily to `models/Fre_Differential_Transformerv3.py`.

## Usage

1. Install Python 3.8. For convenience, execute the following command.

```
pip install -r requirements.txt
```

2. Prepare Data. You can obtain the well pre-processed datasets from [[Google Drive]](https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2?usp=sharing) or [[Baidu Drive]](https://pan.baidu.com/s/1r3KhGd0Q9PJIUZdfEYoymg?pwd=i9iy), Then place the downloaded data in the folder`./dataset`. Here is a summary of supported datasets.


3. Train and evaluate model. We provide the experiment scripts for all benchmarks under the folder `./scripts/`. You can reproduce the experiment results as the following examples:

```
# long-term forecast
bash ./scripts/long_term_forecast/ETT_script/FreDformer_ETTh1.sh
```

4. Develop your own model.

- Add the model file to the folder `./models`. You can follow the `./models/Transformer.py`.
- Include the newly added model in the `Exp_Basic.model_dict` of  `./exp/exp_basic.py`.
- Create the corresponding scripts under the folder `./scripts`.

## Acknowledgement

This library is constructed based on the following repos:

- Time-Series-Library: <https://github.com/thuml/Time-Series-Library>.

All the experiment datasets are public, and we obtain them from the following links:

- Long-term Forecasting: <https://github.com/thuml/Timesnet> and <https://github.com/thuml/iTransformer>.


