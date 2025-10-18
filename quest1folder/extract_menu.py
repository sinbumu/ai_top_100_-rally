import easyocr
import os
import re
import pandas as pd
from PIL import Image
from datetime import datetime, timedelta

def get_meal_type_boundaries(ocr_result):
    """'중식', '석식' 텍스트의 y위치를 찾아 경계선을 반환합니다."""
    lunch_header = next((res for res in ocr_result if '중식' in res[1]), None)
    dinner_header = next((res for res in ocr_result if '석식' in res[1]), None)
    
    lunch_y = lunch_header[0][0][1] if lunch_header else -1
    dinner_y = dinner_header[0][0][1] if dinner_header else float('inf')

    # 중식과 석식 사이의 중간 지점을 경계로 삼습니다.
    boundary = (lunch_y + dinner_y) / 2 if lunch_header and dinner_header else dinner_y
    return boundary

def get_grid_boundaries(ocr_result, image_width):
    """메뉴판 이미지의 컬럼과 로우 경계를 식별합니다."""
    gu_header = next((res for res in ocr_result if '구분' in res[1]), None)
    corner_header = next((res for res in ocr_result if '코너' in res[1]), None)

    if not gu_header or not corner_header:
        return None, None

    corner_column_x_start = gu_header[0][1][0]
    corner_column_x_end = corner_header[0][1][0]
    grid_x_start = corner_column_x_end
    
    num_columns = 5
    column_width = (image_width - grid_x_start) / num_columns
    columns = [{'day': i, 'x_start': grid_x_start + (i * column_width), 'x_end': grid_x_start + ((i + 1) * column_width)} for i in range(num_columns)]

    corner_patterns = {
        '한식A': re.compile(r'한식A'), '한식B': re.compile(r'한식B'),
        '팝업A': re.compile(r'[팝판]업A'), '팝업B': re.compile(r'[팝판]업B'), '양식': re.compile(r'양식'),
        '샐러드바': re.compile(r'샐러드바'), '샐러드': re.compile(r'^샐러드$'), '비건': re.compile(r'비건'),
        '버거&델리': re.compile(r'버거[&＆](델리|밀리)'), '라이스&누들': re.compile(r'라이스[&＆]누들')
    }
    
    row_headers = []
    for bbox, text, conf in ocr_result:
        center_x = (bbox[0][0] + bbox[1][0]) / 2
        if corner_column_x_start < center_x < corner_column_x_end:
            for name, pattern in corner_patterns.items():
                if pattern.search(text):
                    center_y = (bbox[0][1] + bbox[2][1]) / 2
                    row_headers.append({'text': name, 'center_y': center_y})
                    break
    
    sorted_headers = sorted(row_headers, key=lambda x: x['center_y'])
    
    unique_rows = []
    if sorted_headers:
        unique_rows.append(sorted_headers[0])
        for i in range(1, len(sorted_headers)):
            if abs(sorted_headers[i]['center_y'] - unique_rows[-1]['center_y']) > 20:
                unique_rows.append(sorted_headers[i])

    boundaries = [(unique_rows[i]['center_y'] + unique_rows[i+1]['center_y']) / 2 for i in range(len(unique_rows) - 1)]
    rows = [{'corner': h['text'], 'y_start': boundaries[i-1] if i > 0 else 0, 'y_end': boundaries[i] if i < len(boundaries) else float('inf')} for i, h in enumerate(unique_rows)]
    
    return columns, rows

def parse_cell_text(text):
    """하나의 메뉴 셀 텍스트에서 메뉴명, 반찬, 칼로리를 추출합니다."""
    if not text:
        return None, [], None

    # 칼로리 추출
    kcal_match = re.search(r'(\d{1,4}(?:,\d{3})?)\s*kcal', text)
    calories = int(kcal_match.group(1).replace(',', '')) if kcal_match else None
    if kcal_match:
        text = text[:kcal_match.start()] + text[kcal_match.end():]

    lines = [line.strip() for line in text.split('\n') if line.strip()]
    if not lines:
        return None, [], calories

    main_menu = lines[0]
    side_dishes = lines[1:]
    
    return main_menu, side_dishes, calories

def main():
    """메인 실행 함수: 이미지 처리 및 CSV 저장을 총괄합니다."""
    reader = easyocr.Reader(['ko', 'en'])
    
    image_dir = 'menu_images'
    all_files = os.listdir(image_dir)
    image_files = sorted([f for f in all_files if (f.startswith('2025-01') or f.startswith('2025-02')) and f.endswith('.png')])
    
    all_menus_data = []

    for image_file in image_files:
        print(f"--- {image_file} 처리 중 ---")
        image_path = os.path.join(image_dir, image_file)
        
        with Image.open(image_path) as img:
            width, height = img.size
            
        ocr_result = reader.readtext(image_path)
        
        columns, rows = get_grid_boundaries(ocr_result, width)
        meal_boundary_y = get_meal_type_boundaries(ocr_result)
        
        if not columns or not rows:
            print(f"경고: {image_file}에서 그리드를 감지하지 못했습니다.")
            continue
        
        grid_cells = [[[] for _ in columns] for _ in rows]

        for bbox, text, conf in ocr_result:
            center_x = (bbox[0][0] + bbox[1][0]) / 2
            center_y = (bbox[0][1] + bbox[2][1]) / 2
            
            for r_idx, row in enumerate(rows):
                if row['y_start'] <= center_y < row['y_end']:
                    for c_idx, col in enumerate(columns):
                        if col['x_start'] <= center_x < col['x_end']:
                            grid_cells[r_idx][c_idx].append(text)
                            break
                    break

        week_start_date = datetime.strptime(image_file.replace('.png', ''), '%Y-%m-%d')
        
        for r_idx, row_data in enumerate(rows):
            for c_idx, col_data in enumerate(columns):
                cell_text = "\n".join(grid_cells[r_idx][c_idx])
                main_menu, side_dishes, calories = parse_cell_text(cell_text)
                
                if not main_menu:
                    continue
                
                current_date = week_start_date + timedelta(days=c_idx)
                
                center_y_of_row = (row_data['y_start'] + row_data['y_end']) / 2 if row_data['y_end'] != float('inf') else row_data['y_start']
                meal_type = '석식' if center_y_of_row > meal_boundary_y else '중식'
                
                all_menus_data.append({
                    'date': current_date.strftime('%Y-%m-%d'),
                    'day_of_week': current_date.strftime('%A'),
                    'meal_type': meal_type,
                    'corner': row_data['corner'],
                    'menu': main_menu,
                    'side_dishes': ", ".join(side_dishes),
                    'calories': calories
                })

    df = pd.DataFrame(all_menus_data)
    df.to_csv('menu_data.csv', index=False, encoding='utf-8-sig')
    print("\n'menu_data.csv' 파일이 성공적으로 생성되었습니다.")

if __name__ == '__main__':
    main()
