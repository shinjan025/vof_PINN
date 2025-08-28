"""

Description: This module contains classes and functions needed to extract and pre-process data for training RANS-PINN models
Differentiable Programming Framework: PyTorch
Data Handling: Pandas, Numpy
"""

import pandas as pd
import numpy as np
import torch


class CFDsimData(object):

    def __init__(self, SpatioTemporal_Dim, BCDim, GeomDim, numVar, numSim):

        self.spatialDim = SpatioTemporal_Dim
        self.BCDim = BCDim
        self.GeomDim = GeomDim

        self.numVar = numVar
        self.numSim = numSim
        self.op_Max = None
        self.op_Min = None
        self.ip_Mean = None
        self.ip_Std = None
        self.InputData = None
        self.OutputData = None
        
    def extractData(self, folderPath):
        # populate self.InputData and self.OutputData

        df=pd.read_csv(folderPath)

        point_cloud = np.array(df[['CoordinateX', 'CoordinateY']])
        t = np.array(df[['t']])
        
        outputs = np.array(df[['Pressure_Dataset_PRES_N_1_1_0','X_Component_Velocity_Dataset_V_X_N_1_1_0', 'Y_Component_Velocity_Dataset_V_Y_N_1_1_0', 'phase_liq_vof_Dataset_UNKNOWN_phase_liq_vof_N_1_1_0']])
        print("Ouputs : ", outputs.shape)
        self.InputData = np.concatenate((point_cloud, t), axis=1)
        self.OutputData = outputs

        self.InputVarNames = ['x', 'y', 't']
        self.OutputVarNames = ['u', 'v', 'p', 'alpha']

        print(f">> Input Data Shape: {self.InputData.shape}")
        print(f">> Output Data Shape: {self.OutputData.shape}")

    def normalizeData(self, *, NormalizationType='MeanStd_MinMax', NormalizationParams=None):
        #        
        if NormalizationType != 'MeanStd_MinMax':
            raise ValueError("Only 'MeanStd_MinMax' (Input: (0,1)-Gaussian, Output: finite support [-1,1]) normalization is supported!")
        if NormalizationParams is not None:
            expected_keys = {'Input_Mean', 'Input_Std', 'Input_VarNames', 'Output_Min', 'Output_Max', 'Output_VarNames'}
            assert expected_keys == NormalizationParams.keys(), f"Missing keys in result: {expected_keys - result.keys()}"
        #
        #        
        print(f">> Normalizing Input Variables - {self.InputVarNames}")
        print(f"   >> Mean: {np.mean(self.InputData, axis=0)}")
        print(f"   >> Std: {np.std(self.InputData, axis=0)}")
        #
        if NormalizationParams is None:
            # Compute mean and std of the input data
            # Use the mean and std to normalize the input data
            # The normalization ensures that the input data has zero mean and unit variance
            self.ip_Mean = np.mean(self.InputData, axis=0)
            self.ip_Std = np.std(self.InputData, axis=0)
            #
        else:
            self.ip_Mean = NormalizationParams['Input_Mean']
            self.ip_Std = NormalizationParams['Input_Std']
        #
        self.InputData = (self.InputData - self.ip_Mean) / self.ip_Std
        #
        print(f">> Normalized Mean: {np.mean(self.InputData, axis=0)}")
        print(f">> Normalized Std: {np.std(self.InputData, axis=0)}")
        #
        print(f">> Normalizing Output Variables - {self.OutputVarNames}")
        print(f">> Min: {np.min(self.OutputData, axis=0)}")
        print(f">> Max: {np.max(self.OutputData, axis=0)}")
        #
        if NormalizationParams is None:
            # Compute MIN and MAX of the output data
            # Compute the range of the output data to be (MIN, MAX)
            # The normalization ensures that the output data is in the range (-1, 1)        
            self.op_Min = np.min(self.OutputData, axis=0)
            self.op_Max = np.max(self.OutputData, axis=0)
            #
        else:
            self.op_Min = NormalizationParams['Output_Min']
            self.op_Max = NormalizationParams['Output_Max']
        #
        self.OutputData = (2 * (self.OutputData - self.op_Min) / (self.op_Max - self.op_Min)) - 1
        #
        print(f">> Normalized Min: {np.min(self.OutputData, axis=0)}")
        print(f">> Normalized Max: {np.max(self.OutputData, axis=0)}")
 
        return {'Input_Mean': self.ip_Mean,
                'Input_Std': self.ip_Std,
                'Input_VarNames': self.InputVarNames,
                'Output_Min': self.op_Min,
                'Output_Max': self.op_Max,
                'Output_VarNames': self.OutputVarNames
                }
        #
    def physics_based_data_normalizer(self, V_norm,L_norm):
        #normalize coordinates, vel inlet  
        self.InputData[:,0:2] = self.InputData[:,0:2]/L_norm
        self.InputData[:,2] = self.InputData[:,2]/(L_norm/V_norm)

        self.OutputData[:,1:3] = self.OutputData[:,1:3]/V_norm
        self.OutputData[:,0] = self.OutputData[:,0]/((V_norm**2)*1000)
       
        print(f">> Data normalized")
        print(f">> InputData max and min : np.max(self.InputData,axis=0), np.min(self.InputData, axis=0)")
        print(f">> outputData max and min : np.max(self.OutputData, axis=0), np.min(self.OutputData, axis=0)")
        return {
                
                }
    def val_physics_based_normalization(self, V_norm,L_norm):
        #normalize coordinates, vel inlet and SDF 
        self.InputData[:,0:2] = self.InputData[:,0:2]/L_norm
        self.InputData[:,2] = self.InputData[:,2]/V_norm
        self.InputData[:,3] = self.InputData[:,3]/L_norm

        self.OutputData[:,0:2] = self.OutputData[:,0:2]/V_norm
        self.OutputData[:,2] = self.OutputData[:,2]/V_norm**2
        self.OutputData[:,3] = self.OutputData[:,3]/(V_norm**3/(L_norm))
        self.OutputData[:,4] = self.OutputData[:,4]/(V_norm**2)
        
        print(f">> Data normalized")

        print(f">> InputData max and min : np.max(self.InputData,axis=0), np.min(self.InputData, axis=0)")
        print(f">> outputData max and min : np.max(self.OutputData, axis=0), np.min(self.OutputData, axis=0)")
        return {
                
                }
        
       
    def val_normalization(self, ip_Mean, ip_Std, op_Min, op_Max):
        # Normalize the input data using the mean and std
        self.InputData = (self.InputData - ip_Mean) / ip_Std
        # Normalize the output data using the min and max
        self.OutputData = (2 * (self.OutputData - op_Min) / (op_Max - op_Min)) - 1
        
        return {
                 'ip_Mean': self.ip_Mean,
                'ip_Std': self.ip_Std,
                'op_Min': self.op_Min,
                'op_Max': self.op_Max
                }
    

class Dataset_4_vofPINN(torch.utils.data.Dataset):
    
    def __init__(self, input_data, output_data):
        self.input_data = input_data
        self.output_data = output_data
    
    def __len__(self):
        return len(self.input_data)

    def __getitem__(self, idx):
        return self.input_data[idx], self.output_data[idx]
    
    