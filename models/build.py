from timm.models import create_model  
# from MetaFG import *
# from MetaFG_meta import *
# from MetaFG_meta_similarityloss import *
from . import DINO_PAA
def build_model(config):
    model_type = config.MODEL.TYPE
    if model_type == 'MetaFG' or model_type == 'MetaFG_meta_similarityloss':
        model = create_model(
                config.MODEL.NAME,
                pretrained=False,
                num_classes=config.MODEL.NUM_CLASSES, 
                drop_path_rate=config.MODEL.DROP_PATH_RATE,
                img_size=config.DATA.IMG_SIZE,
                only_last_cls=config.MODEL.ONLY_LAST_CLS,
                extra_token_num=config.MODEL.EXTRA_TOKEN_NUM,
                meta_dims=config.MODEL.META_DIMS
        )
    elif model_type == 'DINO_PAA':
        model = create_model(
            config.MODEL.NAME,
            pretrained=False,
            num_classes=config.MODEL.NUM_CLASSES,
            backbone=config.MODEL.BACKBONE,
            align_dim=config.MODEL.ALIGN_DIM,
            freeze_backbone=config.MODEL.FREEZE_BACKBONE,
        )

    else:
        raise NotImplementedError(f"Unknown model: {model_type}")

    return model


# if __name__ == '__main__':
#     model = build_model()
