# -*- coding: utf-8 -*-
"""
Created on Mon Oct 14 11:35:05 2024

@author: shinj
"""
from physics_loss_functions import Naviers_Stokes_unsteady_vof, Continuity_unsteady_vof, initial_condition_loss, boundary_condition_loss
import torch
from torch.autograd import Variable
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
import numpy as np
from data_loader_pre_processor import Dataset_4_vofPINN
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from torch.utils.data import DataLoader
torch.manual_seed(1)


def l1_regularization(model, lambda_l1):
     """
     Compute the L1 regularization term for a model's parameters.
    
     Parameters:
        model (torch.nn.Module): The neural network model.
        lambda_l1 (float): The L1 regularization coefficient.
    
     Returns:
        torch.Tensor: The L1 regularization loss.
     """
     l1_loss = 0.0
     for param in model.parameters():
        l1_loss += torch.sum(torch.abs(param))
     return lambda_l1 * l1_loss

class Trainer():
    
    
 
    def __init__(
     self,
     #model: Pinn,
     #output_dir: Path = None,
     lr: float = 0.0005,
     max_iterations: int = 1000,
     batch_size: int = 4500,
     val_batch_size = 100000,
     rho1: float=970, 
     rho2: float=1.25, 
     Re: float=274, 
     We: float=0.155, 
     Fr: float=1, 
     pde_start_epoch: int = 0,
     indicator: int = 1,
     indicator2: int = 0
     
    ):
            
      self.max_iterations=max_iterations
      self.batch_size=batch_size
      self.val_batch_size=val_batch_size
      self.rho1 = rho1
      self.rho2 = rho2
      self.lr = lr
      self.We = We
      self.Re=Re
      self.Fr = Fr
      self.pde_start_epoch = pde_start_epoch
      self.indicator = indicator
      self.indicator2 = indicator2


    
        
    def training_via_gradient_descent(self,mu, unet, vnet, pnet, alphanet, collocation, val_collocation, training_data, val_data, max_iterations, inputs_ic, outputs_ic, boundary_inputs):

        optimizer1 = torch.optim.Adam(unet.parameters(),lr=self.lr)
        optimizer2 = torch.optim.Adam(vnet.parameters(),lr=self.lr)
        optimizer3 = torch.optim.Adam(pnet.parameters(),lr=self.lr)
        optimizer4 = torch.optim.Adam(alphanet.parameters(),lr=self.lr)

        
        # Define the scheduler
         # Define schedulers for each optimizer
        scheduler1 = StepLR(optimizer1, step_size=50, gamma=0.3)
        scheduler2 = StepLR(optimizer2, step_size=50, gamma=0.3)
        scheduler3 = StepLR(optimizer3, step_size=50, gamma=0.3)
        scheduler4 = StepLR(optimizer4, step_size=50, gamma=0.3)

        # scheduler1 = CosineAnnealingLR(optimizer1, T_max=self.max_iterations, eta_min=1e-6)
        # scheduler2 = CosineAnnealingLR(optimizer2, T_max=self.max_iterations, eta_min=1e-6)
        # scheduler3 = CosineAnnealingLR(optimizer3, T_max=self.max_iterations, eta_min=1e-6)
        # scheduler4 = CosineAnnealingLR(optimizer4, T_max=self.max_iterations, eta_min=1e-6)


        dataset_4_training = Dataset_4_vofPINN(torch.from_numpy(collocation).to("cuda").float().requires_grad_(True), 
                         torch.from_numpy(training_data).to("cuda").float())
        
        dataloader = DataLoader(dataset_4_training, 
                        batch_size=self.batch_size, 
                        shuffle=False)
        #print(f">> Dataloader created {len(dataloader)} batches of size {self.batch_size}!")

              

        
        pt_all_zeros = Variable(torch.from_numpy(np.zeros((self.batch_size))).float(), requires_grad=False).to(device)
        

              
        def compute_validation_loss( unet, vnet, pnet, alphanet, val_collocation, val_data, epoch):
            #
            # Forward pass to compute predictions
            val_collocation = torch.from_numpy(val_collocation).to(device).float()
            val_data = torch.from_numpy(val_data).to(device).float()
            with torch.no_grad():
               u = unet(val_collocation)
               v = vnet(val_collocation)
               p = pnet(val_collocation)
               alpha = alphanet(val_collocation)
            #
             
            p_t = val_data[:, 0].to(device).float() # u velocity
            u_t = val_data[:, 1].to(device).float() # v velocity
            v_t = val_data[:, 2].to(device).float() # pressure
            alpha_t = val_data[:, 3].to(device).float() # volume fraction

            # define the loss function and compute the PDE residuals
            mse_cost_function = torch.nn.MSELoss()

            mse_data_1 = mse_cost_function(u.squeeze(), u_t)
            mse_data_2 = mse_cost_function(v.squeeze(), v_t)   
            mse_data_3 = mse_cost_function(p.squeeze(), p_t)
            mse_data_4 = mse_cost_function(alpha.squeeze(), alpha_t)



            # Compute the weighted sum
            loss_Data = mse_data_1 + mse_data_2 + mse_data_3 + mse_data_4 #+ mse_pde_1**2 + mse_pde_2**2 +mse_pde_3**2
            

            #plot figures for alpha
            if epoch % 50 == 0:
                import matplotlib.pyplot as plt
                plt.figure(figsize=(12, 16))

                plt.scatter(val_collocation[:103632, 0].cpu().numpy(), val_collocation[:103632, 1].cpu().numpy(), c=alpha[:103632].squeeze().cpu().numpy(), cmap='viridis', s=1)
                plt.colorbar(label='Alpha')
                plt.title(f'Alpha at Epoch {epoch}')
                plt.xlabel('X Coordinate')
                plt.ylabel('Y Coordinate')
                plt.savefig(f'alpha_epoch_{epoch}.png')
                plt.close()
            #store validation loss values for plotting
            #self.log_train_val_loss[global_step] = loss_Data.cpu().detach().numpy()
            return loss_Data
        
        for epoch in range(max_iterations):
            optimizer1.zero_grad() # to make the gradients zero
            optimizer2.zero_grad() 
            optimizer3.zero_grad() 
            optimizer4.zero_grad() 
                                    
            #data mini_batching
            for batch_idx, (inputs, targets) in enumerate(dataloader):         
               
              # Extracting inputs and targets from the batch 
              pt_x_collocation = inputs[:, 0].to(device).float() # x coordinates
              pt_y_collocation = inputs[:, 1].to(device).float() # y coordinates
              t_collocation = inputs[:, 2].to(device).float() # time coordinates

              p = targets[:, 0].to(device).float() # u velocity
              u = targets[:, 1].to(device).float() # v velocity
              v = targets[:, 2].to(device).float() # pressure
              alpha = targets[:, 3].to(device).float() # volume fraction
              
             # are there any NaN values in the inputs or targets?
              if torch.isnan(targets).any() : #or torch.isnan(targets).any():
                  print("NaN values found in inputs or targets.")
                  continue
              
             #are there any NaN values in the outputs of the networks?
              if torch.isnan(unet(inputs)).any() or torch.isnan(vnet(inputs)).any() or torch.isnan(pnet(inputs)).any() or torch.isnan(alphanet(inputs)).any():
                  print("NaN values found in the outputs of the networks.")
                  continue

             
              #print("alpha net shape:", vnet(inputs))
              
              # define the loss function and compute the PDE residuals
              mse_cost_function = torch.nn.MSELoss()
              
              
             
              inputs = inputs.to(device).float()
              
              

              mse_data_1 = mse_cost_function(unet(inputs).squeeze(), u)
              mse_data_2 = mse_cost_function(vnet(inputs).squeeze(), v)   
              mse_data_3 = mse_cost_function(pnet(inputs).squeeze(), p)
              mse_data_4 = mse_cost_function(alphanet(inputs).squeeze(), alpha)

              #add regularization to volume fraction
              regularization_2 = alpha*(1-alpha)
              lambda_reg = 0.02
              mse_data_4 += lambda_reg * torch.mean(regularization_2)
              
            	#calculate the PDE residuals
              mse_pde_1, mse_pde_2 = Naviers_Stokes_unsteady_vof(inputs, mu, unet, vnet, pnet, alphanet, self.rho1, self.rho2, self.Re, self.We, self.Fr)
              mse_pde_3 = Continuity_unsteady_vof(inputs,unet, vnet,alphanet)
              

              total_pde_loss = 0.01*mse_pde_1**2+ 0.01*mse_pde_2**2 + mse_pde_3**2

              #calculate initial condition loss
              initial_condition_loss_1 = initial_condition_loss(unet, vnet, pnet, alphanet, inputs_ic, outputs_ic)     

              #calculate boundary condition loss for alpha 
              alpha_bc_loss = boundary_condition_loss(alphanet, boundary_inputs)
              

              # Compute L1 regularization for each model
              lambda_l1 = 1e-4  # L1 regularization coefficient
              l1_loss_unet = l1_regularization(unet, lambda_l1)
              l1_loss_vnet = l1_regularization(vnet, lambda_l1)
              l1_loss_pnet = l1_regularization(pnet, lambda_l1)
              l1_loss_alphanet = l1_regularization(alphanet, lambda_l1) 
             # Combining the loss functions

              if epoch <= self.pde_start_epoch:
                  indicator = 0

              if epoch > self.pde_start_epoch:
                  indicator = 1
         
              # Enable tanh activation after 100 epochs
              if epoch == 100:
                   alphanet.use_tanh = True
              
              loss =  mse_data_1 + mse_data_2 + mse_data_3 + mse_data_4  + indicator*(total_pde_loss[~torch.isnan(total_pde_loss)])  + l1_loss_unet+ l1_loss_vnet+ l1_loss_pnet + l1_loss_alphanet + 0.001*initial_condition_loss_1 + 0.01*alpha_bc_loss
        
              #loss =  (mse_data_1**2 + mse_data_2**2 + mse_data_3**2 + mse_data_4**2)/(mse_data_1+mse_data_2+mse_data_3+mse_data_4+1e-5) 
            
              loss.backward() # This is for computing gradients using backward propagation
              
              
              optimizer1.step() 
              optimizer2.step()
              optimizer3.step()
              optimizer4.step()
              


            with torch.autograd.no_grad():
            	     print(epoch,"epoch, Traning Loss batch:",loss.data)
                        # Step the schedulers after each epoch

                      
            scheduler1.step()
            scheduler2.step()
            scheduler3.step()
            scheduler4.step()

          # calculate validation error
            compute_validation = compute_validation_loss( unet, vnet, pnet, alphanet, val_collocation, val_data, epoch)
            print(f"Epoch {epoch+1}/{max_iterations}, Validation Loss: {compute_validation.item()}")
                  
            if epoch % 50 == 0:
                # Save the models every 50 epochs
                torch.save(unet.state_dict(), "unet.pth")
                torch.save(vnet.state_dict(), "vnet.pth")
                torch.save(pnet.state_dict(), "pnet.pth")
                torch.save(alphanet.state_dict(), "alphanet.pth")  
        
            
            
                
        


    