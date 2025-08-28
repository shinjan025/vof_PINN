# -*- coding: utf-8 -*-
"""
Created on Mon Oct 14 11:00:51 2024

Repository for physics based loss functions. 
Use Autograds for differentiation of the outputs of the neural networks. 
Use the outputs of the neural networks as inputs to the physics based loss functions.
Inputs needed : collocation points, models, and physical quantities. 

@author: shinj
"""

import torch
import torch.nn as nn
from torch.autograd import Variable
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
import pandas as pd
import numpy as np





def Naviers_Stokes_unsteady_vof(inputs, mu, unet, vnet, pnet,alpha_net,rho1, rho2, Re, We, Fr):
    # the dependent variable u is given by the network based on independent variables x,t
    # Extracting inputs and targets from the batch 
    x = inputs[:, 0].to(device).float() # x coordinates
    y = inputs[:, 1].to(device).float() # y coordinates
    t = inputs[:, 2].to(device).float() # time coordinates
   
    #print("x ",x)
   
   
   # print(f"x shape: {x.shape}, y shape: {y.shape}, t shape: {t.shape}")
    if x.dim() == 1:
     x = x.unsqueeze(1)  # Add an extra dimension to make it [N, 1]
    if y.dim() == 1:
     y = y.unsqueeze(1)
    if t.dim() == 1:
     t = t.unsqueeze(1)
     
    
    u = unet(inputs)
    v = vnet(inputs)
    p = pnet(inputs)

    alpha = alpha_net(inputs)  # Assuming alpha is also a function of x, y, t
    
    #creating tensors for derivatives   
    alpha_xty = torch.autograd.grad(alpha.sum(), inputs, create_graph=True)[0][:,:3]
    u_xty = torch.autograd.grad(u.sum(), inputs, create_graph=True)[0][:,:3]
    v_xty = torch.autograd.grad(v.sum(), inputs, create_graph=True)[0][:,:3]
    p_xty = torch.autograd.grad(p.sum(), inputs, create_graph=True)[0][:,:3]

    #extracting single derivatives of alpha, u, v, p with respect to x,y,t
    alpha_t = alpha_xty[:, 2].unsqueeze(1)  # time derivative of alpha
    alpha_x = alpha_xty[:, 0].unsqueeze(1)  # x derivative of alpha
    alpha_y = alpha_xty[:, 1].unsqueeze(1)  # y derivative of alpha 

    # extraxting double derivatives of alpha with respect to x,y
    alpha_x_x = torch.autograd.grad(alpha_x.sum(), inputs, create_graph=True)[0][:,0].unsqueeze(1)
    alpha_y_y = torch.autograd.grad(alpha_y.sum(), inputs, create_graph=True)[0][:,1].unsqueeze(1)
   
    u_t = u_xty[:, 2].unsqueeze(1)  # time derivative of u
    u_x = u_xty[:, 0].unsqueeze(1)  # x derivative of u      
    u_y = u_xty[:, 1].unsqueeze(1)  # y derivative of u

    v_t = v_xty[:, 2].unsqueeze(1)  # time derivative of v
    v_x = v_xty[:, 0].unsqueeze(1)  # x derivative of v     
    v_y = v_xty[:, 1].unsqueeze(1)  # y derivative of v

    p_t = p_xty[:, 2].unsqueeze(1)  # time derivative of p
    p_x = p_xty[:, 0].unsqueeze(1)  # x derivative of p  
    p_y = p_xty[:, 1].unsqueeze(1)  # y derivative of p

    K = - (alpha_x_x + alpha_y_y)/torch.sqrt(alpha_x**2 + alpha_y**2)  # Assuming alpha_x_x and alpha_y_y are defined as second derivatives of alpha


    # Extracting double derivatives of u, v, p with respect to x, y, t
    u_x_x = torch.autograd.grad(u_x.sum(), inputs, create_graph=True)[0][:,0].unsqueeze(1)
    u_y_y = torch.autograd.grad(u_y.sum(), inputs, create_graph=True)[0][:,1].unsqueeze(1)

    v_x_x = torch.autograd.grad(v_x.sum(), inputs, create_graph=True)[0][:,0].unsqueeze(1)
    v_y_y = torch.autograd.grad(v_y.sum(), inputs, create_graph=True)[0][:,1].unsqueeze(1)
    
    
    
    pdex = (rho1/rho2)*(u*u_x+u*v_x + u_t) - p_x - ((u_x_x) + (u_y_y))/Re - K*alpha_x/We 
    print("loss for x component of Navier-Stokes: ", pdex.mean().item())

    pdey = (rho1/rho2)*(v*u_y+v*v_y  + v_t) - p_y - ((v_x_x) - (mu)*(v_y_y))/Re - K*alpha_y/We + 1/Fr**2
    print("loss for y component of Navier-Stokes: ", pdey.mean().item())

    pdex_norm = pdex.max().to('cuda').double()
    pdex = pdex.mean(axis=0).to('cuda').double()  #/(pdex_norm+0.00001)
    
    pdey_norm = pdey.max().to('cuda').double()
    pdey = pdey.mean(axis=0).to('cuda').double()  #/(pdey_norm+0.00001) 
    return (pdex, pdey) 


def Naviers_Stokes_Steady(x,y, mu, unet, vnet, pnet, Re):
    u = unet(x,y)
    v = vnet(x,y)
    p = pnet(x,y)
    
    # the dependent variable u is given by the network based on independent variables x,t
    ## Based on our f = du/dx - 2du/dt - u, we need du/dx and du/dt
    #u = output[:,0]
    #v = output[:,1]
    #p = output[:,2]

    

    u_x = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    u_x_x = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
    
    u_y = torch.autograd.grad(u.sum(), y, create_graph=True)[0]
    u_y_y = torch.autograd.grad(u_y.sum(), y, create_graph=True)[0] 
    
    v_x = torch.autograd.grad(v.sum(), x, create_graph=True)[0]
    v_x_x = torch.autograd.grad(v_x.sum(), x, create_graph=True)[0]
    
    v_y = torch.autograd.grad(v.sum(), y, create_graph=True)[0]
    v_y_y = torch.autograd.grad(v_y.sum(), y, create_graph=True)[0] 
    
    p_x = torch.autograd.grad(p.sum(), x, create_graph=True)[0]
    p_y = torch.autograd.grad(p.sum(), y, create_graph=True)[0]
    
    pdex = u*u_x+u*v_x - p_x - ((u_x_x) + (u_y_y))/Re 
    pdey = v*u_y+v*v_y - p_y - ((v_x_x) + (v_y_y))/Re 
    return (pdex, pdey)


def Continuity_unsteady_vof(inputs, unet, vnet,alpha_net):


    
    u = unet(inputs)
    v = vnet(inputs)    
    alpha = alpha_net(inputs) 


    #creating tensors for derivatives   
    alpha_xty = torch.autograd.grad(alpha.sum(), inputs, create_graph=True)[0][:,:3]
    u_xty = torch.autograd.grad(u.sum(), inputs, create_graph=True)[0][:,:3]
    v_xty = torch.autograd.grad(v.sum(), inputs, create_graph=True)[0][:,:3]
       
    #extracting single derivatives of alpha, u, v with respect to x,y,t   
    alpha_t = alpha_xty[:,2].unsqueeze(1)  # time derivative of alpha

    u_x = u_xty[:,0].unsqueeze(1)
    v_y = v_xty[:,1].unsqueeze(1)

    pde_cont = alpha_t+alpha*(u_x+v_y)
    print("loss for continuity equation: ", pde_cont.mean().item())
    
    pde_cont_norm = pde_cont.max().to('cuda')
    pde_cont = pde_cont.mean(axis=0).to('cuda')  #/(pde_cont_norm+0.00001)
    return (pde_cont)


def boundary_condition_loss(alphanet, boundary_inputs):
    """
    Compute the loss for the boundary condition.
    
    Parameters:
        model (torch.nn.Module): The neural network model.
        boundary_inputs (torch.Tensor): Inputs corresponding to the boundary condition.
        boundary_targets (torch.Tensor): Target values for the boundary condition.
    
    Returns:
        torch.Tensor: The boundary condition loss.
    """
    #u = unet(boundary_inputs)
    #v = vnet(boundary_inputs)
    #convert boundary inputs to device 

    boundary_inputs = torch.from_numpy(boundary_inputs).to(device).float().requires_grad_(True)
    alpha = alphanet(boundary_inputs)
    # Assuming boundary_targets is a tensor with shape [N, 3] where N is the number of boundary points
    boundary_targets = torch.zeros([len(boundary_inputs),3], device=device)   
    
    #calculate derivative of alpha with respect to x,y
    alpha_xty = torch.autograd.grad(alpha.sum(), boundary_inputs, create_graph=True)[0][:,:3]
    alpha_x = alpha_xty[:, 0].unsqueeze(1)
    alpha_y = alpha_xty[:, 1].unsqueeze(1)
    
    loss = torch.nn.MSELoss()(alpha_x, boundary_targets[:,0].unsqueeze(1).to(device).float()) + \
           torch.nn.MSELoss()(alpha_y, boundary_targets[:,1].unsqueeze(1).to(device).float()) + \
           torch.nn.MSELoss()(alpha, boundary_targets[:,2].unsqueeze(1).to(device).float())
           #torch.nn.MSELoss()(v.squeeze(), v_t)
    
    return loss


def initial_condition_loss(unet, vnet, alphanet, pnet, ic_inputs, ic_targets):
    """
    Compute the loss for the initial condition.
    
    Parameters:
        model (torch.nn.Module): The neural network model.
        initial_inputs (torch.Tensor): Inputs corresponding to the initial condition (e.g., t=0).
        initial_targets (torch.Tensor): Target values for the initial condition.
    
    Returns:
        torch.Tensor: The initial condition loss.
    """

    # change the ic_inputs and ic_targets to tensors
    ic_inputs = torch.from_numpy(ic_inputs).to(device).float()
    ic_targets = torch.from_numpy(ic_targets).to(device).float()

    #true initial conditions
    u_t = ic_targets[:,1].to(device).float()  # u velocity
    v_t = ic_targets[:,2].to(device).float()  # v velocity
    p_t = ic_targets[:,0].to(device).float()  # pressure
    alpha_t = ic_targets[:,3].to(device).float()  # volume fraction
    inputs = ic_inputs.to(device).float()
    
    #predicted initial conditions
    u = unet(inputs)
    v = vnet(inputs)
    p = pnet(inputs)
    alpha = alphanet(inputs)

    loss = torch.nn.MSELoss()(u.squeeze(), u_t) + \
           torch.nn.MSELoss()(v.squeeze(), v_t) + \
           torch.nn.MSELoss()(p.squeeze(), p_t) + \
           torch.nn.MSELoss()(alpha.squeeze(), alpha_t)
    return loss