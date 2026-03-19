import torch
from ptflops import get_model_complexity_info
from models.cnn.baseline_cnn import BaselineCNN
from models.vit.tiny_vit import TinyViT
from timm import create_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

models = {
    "CNN Baseline": (BaselineCNN(), (3, 32, 32)),
    "TinyViT": (TinyViT(), (3, 32, 32)),
    "ViT Base": (create_model('vit_base_patch16_224', pretrained=False, num_classes=10), (3, 224, 224))
}

for name, (model, input_size) in models.items():
    model.to(device)
    model.eval()
    
 
    n_params = sum(p.numel() for p in model.parameters())
    
    try:
        macs, params_str = get_model_complexity_info(
            model, input_size,
            as_strings=True,
            print_per_layer_stat=False,
            verbose=False
        )
    except:
        macs = "N/A"
    
    print(f"Model: {name}")
    print(f"  Parameters: {n_params:,} ({params_str if macs!='N/A' else 'N/A'})")
    print(f"  FLOPs: {macs}")
    print("-"*50)