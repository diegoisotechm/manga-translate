"""Utilidades para dibujar texto en imágenes (Linux Optimized)."""

from PIL import Image, ImageDraw, ImageFont
import textwrap
import cv2
import numpy as np
import os
from src.bbox import BoundingBox

def find_font(font_name):
    """Busca una fuente en las carpetas estándar de Linux o usa la ruta dada."""
    if os.path.exists(font_name):
        return font_name
    
    # Rutas comunes para fuentes CJK en Linux
    linux_fonts = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/takao-gothic/TakaoGothic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    ]
    
    for path in linux_fonts:
        if os.path.exists(path):
            return path
    return None

def get_font_size_for_box(text, bbox_width, bbox_height, font_path, max_size=100, min_size=5):
    """
    Find the largest font size that fits text within a bounding box
    """
    actual_font_path = find_font(font_path)
    if not actual_font_path:
        raise FileNotFoundError(f"No se encontró una fuente válida. Intenta instalar 'fonts-noto-cjk'.")

    # Create a temporary image and draw object for measuring actual text bounds
    temp_image = Image.new('RGB', (bbox_width, bbox_height), color='white')
    temp_draw = ImageDraw.Draw(temp_image)
    
    def text_fits(size):
        """Check if text fits within bounds at the given font size"""
        try:
            font = ImageFont.truetype(actual_font_path, size)
            
            # Calculate wrapped text dimensions
            avg_char_width = font.getlength('M')
            chars_per_line = max(1, int(bbox_width * 0.80 / avg_char_width))
            wrapped_lines = textwrap.wrap(text, width=chars_per_line, break_long_words=False)
            
            if not wrapped_lines: return None, None

            line_height = font.getbbox('Ay')[3]
            max_line_width = 0
            total_text_height = 0
            current_y = 0
            
            for line in wrapped_lines:
                line_bbox = temp_draw.textbbox((0, current_y), line, font=font)
                line_width = line_bbox[2] - line_bbox[0]
                line_height_actual = line_bbox[3] - line_bbox[1]
                max_line_width = max(max_line_width, line_width)
                total_text_height = current_y + line_height_actual
                current_y += line_height * 1.15
            
            if max_line_width <= bbox_width * 0.80 and total_text_height <= bbox_height * 0.80:
                return font, wrapped_lines
        except Exception:
            pass
        return None, None
    
    # Binary search for optimal font size
    left = min_size
    right = max_size
    best_font = None
    best_wrapped_lines = None
    
    while left <= right:
        mid = (left + right) // 2
        font, wrapped_lines = text_fits(mid)
        
        if font is not None:
            best_font = font
            best_wrapped_lines = wrapped_lines
            left = mid + 1
        else:
            right = mid - 1
    
    if best_font and best_wrapped_lines:
        return best_font, best_wrapped_lines
    
    # Fallback
    fallback_size = int(min(bbox_width, bbox_height) * 0.20)
    fallback_size = max(min_size, min(fallback_size, max_size))
    font = ImageFont.truetype(actual_font_path, fallback_size)
    avg_char_width = font.getlength('M')
    chars_per_line = max(1, int(bbox_width * 0.90 / avg_char_width))
    wrapped_lines = textwrap.wrap(text, width=chars_per_line)
    return font, wrapped_lines

def draw_text_with_outline(draw, text, position, font, fill_color='black', outline_color='white', outline_width=2):
    """Draw text with an outline (stroke)"""
    x, y = position
    # Dibujar contorno
    for adj in range(-outline_width, outline_width + 1):
        for adj2 in range(-outline_width, outline_width + 1):
            if adj == 0 and adj2 == 0: continue
            draw.text((x + adj, y + adj2), text, font=font, fill=outline_color)
    # Dibujar texto principal
    draw.text(position, text, font=font, fill=fill_color)

def draw_text_on_image(image: Image.Image, box_texts, bubble_masks, font_path):
    """
    Draw translated text on the original image within bubble interior shapes
    """
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    
    for bbox, translated_text in box_texts:
        if not translated_text or not translated_text.strip():
            continue
        
        if not isinstance(bbox, BoundingBox):
            bbox = BoundingBox.from_list(bbox) if isinstance(bbox, list) else BoundingBox.from_tuple(bbox)
        
        if bbox not in bubble_masks:
            continue
        
        bubble_mask = bubble_masks[bbox]
        x1, y1, x2, y2 = int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2)
        
        mask_points = cv2.findNonZero(bubble_mask)
        if mask_points is None or len(mask_points) == 0:
            mask_x, mask_y, mask_w, mask_h = 0, 0, x2 - x1, y2 - y1
        else:
            mask_rect = cv2.boundingRect(mask_points)
            mask_x, mask_y, mask_w, mask_h = mask_rect
        
        interior_width = mask_w
        interior_height = mask_h
        
        if interior_width < 20 or interior_height < 20:
            continue
        
        font, wrapped_lines = get_font_size_for_box(translated_text, interior_width, interior_height, font_path=font_path)
        
        line_height = font.getbbox('Ay')[3] * 1.15
        total_text_height = len(wrapped_lines) * line_height
        
        interior_start_x = x1 + mask_x
        interior_start_y = y1 + mask_y
        interior_center_x = interior_start_x + interior_width / 2
        interior_center_y = interior_start_y + interior_height / 2
        
        start_y = interior_center_y - total_text_height / 2
        
        current_y = start_y
        for line in wrapped_lines:
            line_width = font.getlength(line)
            start_x = interior_center_x - line_width / 2
            
            draw_text_with_outline(
                draw,
                line,
                (int(start_x), int(current_y)),
                font,
                fill_color='black',
                outline_color='white',
                outline_width=2
            )
            current_y += line_height
    
    return image