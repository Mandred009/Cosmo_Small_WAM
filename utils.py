# A script for various utility functions and classes

import yaml

CONFIG_PATH = "config.yaml"

def get_config(config_path:str=CONFIG_PATH):
    with open(config_path,'r') as file:
        config = yaml.safe_load(file)
    return config