import numpy as np
import cv2

def read_image(image_file, gray_scale=False):
    image_src = cv2.imread(image_file)
    if gray_scale:
        image_src = cv2.cvtColor(image_src, cv2.COLOR_BGR2GRAY)
    else:
        image_src = cv2.cvtColor(image_src, cv2.COLOR_BGR2RGB)
    return image_src



def crop_image(image_src, row_index, column_index, length, width):
    image_shape = image_src.shape
    
    length = abs(length)
    width = abs(width)
    
    start_row = row_index if row_index >= 0 else 0
    start_column = column_index if column_index >= 0 else 0

    end_row = length + start_row
    end_row = end_row if end_row <= image_shape[0] else image_shape[0]
    
    end_column = width + start_column
    end_column = end_column if end_column <= image_shape[1] else image_shape[1]
    
    image_cropped = image_src[start_row:end_row, start_column:end_column]

    assert image_cropped.shape[:2] == (100, 100), f"cropped image shape {image_cropped.shape[:2]} does not match expected (100, 100)"

    return image_cropped


def split_image(image_file, row_pixels, column_pixels, gray_scale=False, drop_blank=False):
    row_index = 2
    column_index = 2
    length = 100
    width = 100
    buffer = 2
    image_matrix = []
    image_src = read_image(image_file=image_file, gray_scale=gray_scale)

    while row_index < row_pixels:
        while column_index < column_pixels:
            image_cropped = crop_image(image_src=image_src, row_index=row_index, column_index=column_index, length=length, width=width)
            image_matrix.append(image_cropped)
            column_index += width + buffer
        row_index += length + buffer
        column_index = 2

    # drop blank image
    if drop_blank:
        del image_matrix[-1]

    return image_matrix

