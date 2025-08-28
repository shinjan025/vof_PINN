import numpy as np
import pandas as pd

from data_loader_pre_processor import CFDsimData
from trainer_class import Trainer
import torch
torch.manual_seed(10)

from Model_archs import MLP_Net, MLP_SiREN_Net, MLP_Net_tanh
import sys

def initialize_weights(model):
    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear) or isinstance(layer, torch.nn.Conv2d):
            torch.nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)  # Initialize biases to zero
                
def main():
    # Define parameters
    SpatioTemporal_Dim = 3  # x, y, t
    BCDim = 2  # x, y
    GeomDim = 2  # x, y
    numVar = 4  # u, v, p, alpha
    numSim = 1  # single simulation for now
    v_norm, l_norm = 0.14, 0.001008
    # Redirect stdout to a log file
    log_file = open("run_log_25aug_2_batchsize4500.txt", "w")
    sys.stdout = log_file

# Example: Print statements will now go to the log file
    print("This will be written to the log file.")
    print("Logging loss values and other outputs...")

    # Initialize CFDsimData object
    cfd_data = CFDsimData(SpatioTemporal_Dim, BCDim, GeomDim, numVar, numSim)
    
    # Extract data from CSV file for training
    folderPath = 'training_data_selfsampled_dataset2_15Aug.csv'  # Update with your actual path
    cfd_data.extractData(folderPath)
    
    # Normalize data
    cfd_data.physics_based_data_normalizer(v_norm, l_norm)
    
    print(cfd_data.ip_Mean, cfd_data.ip_Std, cfd_data.op_Min, cfd_data.op_Max)

    # Prepare collocation points and training data
    collocation_points = cfd_data.InputData  # x, y, t
    training_data = cfd_data.OutputData
    print("training data :", training_data.shape)
    
    # prepare validation data
    
    val_data = CFDsimData(SpatioTemporal_Dim, BCDim, GeomDim, numVar, numSim)
    folderPath_val = 'validation_dataset2_15Aug.csv'
    val_data.extractData(folderPath_val)
    
    #use normalization factors from training data
    val_data.physics_based_data_normalizer(v_norm, l_norm)
    
    val_collocation = val_data.InputData
    val_target = val_data.OutputData
    
    # craete initial condition data
    ic_data = CFDsimData(SpatioTemporal_Dim, BCDim, GeomDim, numVar, numSim)
    folderPath_ic = 'initial_condition_selfsampled_dataset2.csv'
    ic_data.extractData(folderPath_ic)
    #use normalization 
    ic_data.physics_based_data_normalizer(v_norm, l_norm)
    ic_collocation = ic_data.InputData
    ic_target = ic_data.OutputData
    print(ic_target.shape)
    
    # prepare boundary condition data
    
    df=pd.read_csv("boundary_condition_alpha_selfsampled_dataset2.csv")
    input_target_bc = np.array(df)
            
    # Initialize models
    unet = MLP_Net().to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    vnet = MLP_Net().to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    pnet = MLP_Net().to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    #alphanet = MLP_Net_tanh().to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    alphanet=MLP_Net().to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    
    # Initialize weights if no checkpoint
    initialize_weights(unet)
    initialize_weights(vnet)
    initialize_weights(pnet)
    initialize_weights(alphanet)    

    # Initialize Trainer
    trainer = Trainer()

    # Train the models
    mu = 0.001  # Example value for mu
    max_iterations = 1000  # Example number of iterations

    trainer.training_via_gradient_descent(mu, unet, vnet, pnet, alphanet,
                                          collocation_points, val_collocation, training_data, val_target,
                                          max_iterations, ic_collocation, ic_target, input_target_bc)
    
    print("Training completed successfully!")
    # Save the trained models if needed 
    log_file.close()
    
# run the main function
if __name__ == "__main__":
    main()


