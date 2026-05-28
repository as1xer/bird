from data import build
from config import get_config
from main import parse_option

args, config = parse_option()
dataset_train, config.MODEL.NUM_CLASSES = build.build_dataset(is_train=True, config=config)
print(config.MODEL.NUM_CLASSES)