#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 28 10:34:02 2024

@author: acta
"""

import  torch 

def get_device(gpu_index=0):
    if torch.cuda.is_available() and gpu_index < torch.cuda.device_count():
        gpu_name = torch.cuda.get_device_name(gpu_index) 
        # print("sde",gpu_name)
        return torch.device(f"cuda:{gpu_index}")
    return torch.device("cpu")

# device=get_device(gpu_index=2)
# print(device)