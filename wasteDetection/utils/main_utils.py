import os
import sys
import yaml
import base64

from wasteDetection.exception import AppException
from wasteDetection.logger import logging


def read_yaml_file(file_path: str) -> dict:
    try:
        with open(file_path, "rb") as yaml_file:
            logging.info("Read yaml file successfully")
            return yaml.safe_load(yaml_file)

    except Exception as e:
        raise AppException(e, sys) from e
    
    
def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    try:
        if replace:
            if os.path.exists(file_path):
                os.remove(file_path)

        # Create directory if not exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, "w") as file:
            yaml.dump(content, file)

        logging.info("Successfully write_yaml_file")

    except Exception as e:
        raise AppException(e, sys) from e
    
    
def decodeImage(imgstring, fileName):
    try:
        imgdata = base64.b64decode(imgstring)

        os.makedirs("./data", exist_ok=True)

        with open(os.path.join("./data", fileName), "wb") as f:
            f.write(imgdata)

        logging.info(f"Image decoded and saved at ./data/{fileName}")

    except Exception as e:
        raise AppException(e, sys) from e


def encodeImageIntoBase64(croppedImagePath):
    try:
        with open(croppedImagePath, "rb") as f:
            return base64.b64encode(f.read())

    except Exception as e:
        raise AppException(e, sys) from e