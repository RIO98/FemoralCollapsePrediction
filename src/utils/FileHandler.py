import cv2
import os
import numpy as np
from src.utils import mhd


class FileHandler:

    @staticmethod
    def load_image(filename):
        _, ext = os.path.splitext(os.path.basename(filename))

        if ext in ('.mha', '.mhd'):
            [img, img_header] = mhd.read(filename)
            spacing = img_header['ElementSpacing']
            # img.flags.writeable = True
            if img.ndim == 3:
                img = np.transpose(img, (1, 2, 0))
        elif ext in ('.png', '.jpg', '.bmp'):
            img = cv2.imread(filename)
            spacing = None
        else:
            raise NotImplementedError()

        return img, spacing

    @staticmethod
    def save_image(filename, image, spacing=None):

        os.makedirs(os.path.dirname(filename), exist_ok=True)
        _, ext = os.path.splitext(os.path.basename(filename))

        if ext in ('.mha', '.mhd'):
            header = {}
            if spacing is not None:
                header['ElementSpacing'] = spacing
            if image.ndim == 2:
                header['TransformMatrix'] = '1 0 0 1'
                header['Offset'] = '0 0'
                header['CenterOfRotation'] = '0 0'
            elif image.ndim == 3:
                image = image.transpose((2, 0, 1))
                header['TransformMatrix'] = '1 0 0 0 1 0 0 0 1'
                header['Offset'] = '0 0 0'
                header['CenterOfRotation'] = '0 0 0'
            else:
                raise NotImplementedError()
            mhd.write(filename, image, header)

        elif ext in ('.png', '.jpg', '.bmp'):
            cv2.imwrite(filename, image)
        else:
            raise NotImplementedError()

    @staticmethod
    def load_image_w_offset(filename):
        _, ext = os.path.splitext(os.path.basename(filename))

        if ext in ('.mha', '.mhd'):
            [img, img_header] = mhd.read(filename)
            spacing = img_header['ElementSpacing']
            offset = img_header['Offset']
            # img.flags.writeable = True
            if img.ndim == 3:
                img = np.transpose(img, (1, 2, 0))
        elif ext in ('.png', '.jpg', '.bmp'):
            img = cv2.imread(filename)
            spacing = None
        else:
            raise NotImplementedError()

        return img, spacing, offset

    @staticmethod
    def save_image_w_offset(filename, image, offset, spacing=None):

        os.makedirs(os.path.dirname(filename), exist_ok=True)
        _, ext = os.path.splitext(os.path.basename(filename))

        if ext in ('.mha', '.mhd'):
            header = {}
            if spacing is not None:
                header['ElementSpacing'] = spacing
            if image.ndim == 2:
                header['TransformMatrix'] = '1 0 0 1'
                header['Offset'] = offset
                header['CenterOfRotation'] = '0 0'
            elif image.ndim == 3:
                image = image.transpose((2, 0, 1))
                header['TransformMatrix'] = '1 0 0 0 1 0 0 0 1'
                header['Offset'] = offset
                header['CenterOfRotation'] = '0 0 0'
            else:
                raise NotImplementedError()
            mhd.write(filename, image, header)

        elif ext in ('.png', '.jpg', '.bmp'):
            cv2.imwrite(filename, image)
        else:
            raise NotImplementedError()
