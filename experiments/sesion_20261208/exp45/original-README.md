# Fast metabolite identification with Input Output Kernel Regression

This repository contains a Matlab implementation of the CSI:IOKR (Compound Structure Identification: Input Output Kernel Regression) approach proposed in [1]. This approach uses Input Output Kernel Regression for solving the metabolite identification problem.

## Instructions

- Training:

```
% KX_list_train:    cell array containing the training input kernel matrices
% Y_train:          matrix containing the training fingerprint vectors
% ky_param:         struct array containing the information related to the output kernel
% select_param:     struct array containing information related to the parameter selection
% iokr_param:       struct array containing information relative to centering and multiple kernel learning
train_model = Train_IOKR(KX_list_train, Y_train, ky_param, select_param, iokr_param);
```

- Prediction and scoring of the candidates:
 
```
% KX_list_train_test:   cell array containing the input kernel matrices between the training and the test examples
% KX_list_test:         cell array containing the test input kernel matrices
% train_model:          struct array containing the regression model and information on the training data
% Y_train:              matrix containing the training fingerprints
% Y_C_test:             cell array containing the candidate fingerprints
%                       (each element of the cell array corresponds to a candidate set)
% iokr_param:           struct array containing information relative to centering and multiple kernel learning
score = Test_IOKR(KX_list_train_test, KX_list_test, train_model, Y_train, Y_C_test, iokr_param);
```

- Running and evaluating IOKR on the dataset:

```
% datadir:      string corresponding to the directory that contains the data
% results_file: string of the .txt file in which the results should be saved
% iokr_param:   struct array containing information relative to centering and multiple kernel learning
% select_param: struct array containing information related to the parameter selection
% ky_param:     struct array containing the information related to the output kernel
run_IOKR_GNPS(datadir, results_file, iokr_param, select_param, ky_param)
```

## Parameters

Three struct arrays containing some parameters have to be defined:

- **iokr_param**: contains parameters related to centering and multiple kernel learning
    - .center: indicates if the kernels should be centered or not (possible values: 1 or 0)
    - .mkl: indicates which multiple kernel learning approach should be used (possible values: 'unimkl' or 'alignf')

- **select_param**: contains parameter related to the parameter selection
    - .cv_type: type of cross-validation used for parameter selection (possible values: 'cv' or 'loocv')
    - .lambda: vector of values among which the regularization parameter will be selected
    
- **ky_param**: contains parameters related to the output kernel
    - .type: kernel type (possible values: 'linear','polynomial' or 'gaussian')
    - .gamma: vector of values among which the parameter of the gaussian kernel will be selected (only for gaussian kernel)
    - .scale: Vector of values among which the scale of the polynomial kernel will be selected (only for polynomial kernel)
    - .degree: Vector of values among which the degree of the polynomial kernel will be selected (only for polynomial kernel)
    - .offset: Vector of values among which the offset of the polynomial kernel will be selected (only for polynomial kernel)

Example:
```
iokr_param = struct('center',1,'mkl','alignf');
select_param = struct('cv_type','loocv','lambda',10.^(-4:4));
ky_param = struct('type','gaussian','gamma',10.^(-4:4)));
```

## Data
 
The data used in the paper for evaluating the performances of the proposed method are available on ZENODO: https://doi.org/10.5281/zenodo.804241

## Results

The results obtained with CSI:IOKR using the function run_IOKR_GNPS.m are shown in the following table.

| **MKL approach** | **Output kernel** | **Top 1** | **Top 10** | **Top 20** |
| ------------- | ------------- | :---: | :---: | :---: |
| Unimkl  | linear  | 30.74 | 66.29 | 73.86 | 
|   | gaussian    | 30.71 | 68.05 | 75.18 |
| Alignf | linear | 29.11 | 65.95 | 73.27 |
|   | gaussian | 30.02 | 67.66 | 74.90 |

These results have been obtained using the following options:
- The kernels have been centered: ```iokr_param.center = 1```
- The parameters have been selected using leave-one-out cross validation: ```select_param.cv_type = 'loocv'```
- We selected the regularization parameter among the following values: ```select_param.lambda = [1e-5 1e-4 1e-3 1e-2 5e-2 1e-1 5e-1 1 10 100]```
- When using the Gaussian kernel in output, we set its parameter to 0.01: ```ky_param.gamma = 0.01```

## Reference

[1] C. Brouard, H. Shen, K. Dührkop, F. d'Alché-Buc, S. Böcker and J. Rousu: Fast metabolite identification with Input Output Kernel Regression. In the proceedings of 
ISMB 2016, Bioinformatics 32(12): i28-i36, 2016. 