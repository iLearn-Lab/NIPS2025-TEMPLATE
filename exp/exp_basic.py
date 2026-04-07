import os
import torch
from models import  moment_large,moment_small,moment_base,timer_xl,timer


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'moment_large': moment_large,
            'moment_small': moment_small,
            'moment_base':moment_base,
            'timer_xl':timer_xl,
            'timer':timer,
        }
        if args.model == 'Mamba':
            print('Please make sure you have successfully installed mamba_ssm')
            from models import Mamba
            self.model_dict[Mamba] = Mamba

        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
