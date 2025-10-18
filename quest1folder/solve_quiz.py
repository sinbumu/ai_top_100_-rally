import pandas as pd

def solve_q1(df):
    """
    Solves Quest 1: Cooking method analysis.
    1월 13일 주간 중식의 특정 코너에서 '조림', '볶음', '무침', '구이'로 끝나는 반찬 수 분석
    """
    print("--- 1번 문제 풀이 ---")
    
    # 날짜 컬럼을 datetime 객체로 변환
    df['date'] = pd.to_datetime(df['date'])
    
    # 1월 13일 ~ 1월 17일 데이터 필터링
    start_date = '2025-01-13'
    end_date = '2025-01-17'
    week_df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
    
    # 중식 및 특정 코너 필터링
    lunch_df = week_df[week_df['meal_type'] == '중식']
    target_corners = ['한식A', '한식B', '팝업A', '팝업B', '양식']
    target_df = lunch_df[lunch_df['corner'].isin(target_corners)]
    
    # 조리법별 반찬 수 카운트
    cooking_methods = ['조림', '볶음', '무침', '구이']
    counts = {method: 0 for method in cooking_methods}
    
    for side_dishes_str in target_df['side_dishes'].dropna():
        # side_dishes는 쉼표로 구분된 문자열
        side_dishes_list = side_dishes_str.split(',')
        for dish in side_dishes_list:
            dish = dish.strip()
            for method in cooking_methods:
                if dish.endswith(method):
                    counts[method] += 1
                    
    # 개수를 기준으로 내림차순 정렬
    sorted_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    
    # 결과 출력
    result_str = " > ".join([item[0] for item in sorted_counts])
    print(f"결과: {result_str}")
    for method, count in sorted_counts:
        print(f"  - {method}: {count}개")
        
    print("-" * 20)


def solve_q2(df):
    """
    Solves Quest 2: January calorie ranking.
    1월 전체 중식의 특정 코너별 평균 칼로리를 계산하고 내림차순으로 정렬
    """
    print("--- 2번 문제 풀이 ---")

    # 1월 데이터 필터링
    january_df = df[df['date'].dt.month == 1]
    
    # 중식 및 특정 코너 필터링
    lunch_df = january_df[january_df['meal_type'] == '중식']
    target_corners = ['한식A', '한식B', '양식', '팝업A', '팝업B']
    target_df = lunch_df[lunch_df['corner'].isin(target_corners)]
    
    # 코너별 평균 칼로리 계산
    # 'calories'가 0이거나 NaN인 경우를 제외
    target_df = target_df[target_df['calories'].notna() & (target_df['calories'] > 0)]
    avg_calories = target_df.groupby('corner')['calories'].mean().sort_values(ascending=False)
    
    # 결과 출력
    result_str = " > ".join(avg_calories.index.tolist())
    print(f"결과: {result_str}")
    for corner, avg_kcal in avg_calories.items():
        print(f"  - {corner}: {avg_kcal:.2f} kcal")
        
    print("-" * 20)


def solve_q3(df):
    """
    Solves Quest 3: Regional specialty menu analysis.
    1, 2월 전체 메뉴명에 포함된 지역명을 추출하고, 2회 이상 등장한 지역 찾기
    """
    print("--- 3번 문제 풀이 ---")
    
    # 1월, 2월 데이터 필터링 (이미 전체 데이터가 1, 2월이므로 생략 가능)
    target_df = df.copy()
    
    # 분석할 지역명 리스트
    # '안동', '전주' 등은 메뉴의 일부로 자주 등장하므로 리스트에 추가
    # OCR 오류를 고려하여 '베트남' -> '베트님' 추가
    locations = ['나가사키', '안동', '태국', '전주', '베트남', '베트님', '남산', '돈코츠', '마라', '탄탄']
    
    location_counts = {loc: 0 for loc in locations}
    
    # 'menu' 컬럼에서 지역명 카운트
    for menu_name in target_df['menu'].dropna():
        for location in locations:
            if location in menu_name:
                # '베트님'을 '베트남'으로 통일하여 카운트
                if location == '베트님':
                    location_counts['베트남'] += 1
                else:
                    location_counts[location] += 1

    # 2회 이상 등장한 지역 필터링
    frequent_locations = [loc for loc, count in location_counts.items() if count >= 2 and loc not in ['베트님']]
    
    print(f"결과 (2회 이상): {', '.join(frequent_locations)}")
    for loc, count in location_counts.items():
        if loc != '베트님':
             print(f"  - {loc}: {count}회")
             
    print("-" * 20)


def solve_q4(df):
    """
    Solves Quest 4: Calorie comparison of specific menus.
    특정 메뉴 5개의 칼로리를 찾아 내림차순으로 정렬
    """
    print("--- 4번 문제 풀이 ---")
    
    # 분석할 메뉴 리스트
    # OCR 오류 가능성을 고려하여 유사 키워드를 포함
    target_menus_map = {
        '덴가스떡볶이': '덴가스떡볶이', # 데이터에 없음
        '돈코츠라멘': '톤코스라면',   # '돈코츠라멘' -> '톤코스라면'
        '마라탕면': '마라탕면',
        '수제남산왕돈까스': '돈까스', 
        '탄탄면': '탄탄면'           # 데이터에 없음
    }
    
    menu_calories = {}
    
    for canonical_name, search_term in target_menus_map.items():
        # 메뉴명에 검색어가 포함된 모든 행을 찾음
        # OCR 오류로 메뉴명이 다른 텍스트와 붙어있는 경우도 고려
        menu_rows = df[df['menu'].str.contains(search_term, na=False)]
        if not menu_rows.empty:
            # 해당 메뉴의 칼로리를 찾음 (첫 번째 매칭 사용)
            calories = menu_rows['calories'].iloc[0]
            if pd.notna(calories):
                menu_calories[canonical_name] = calories
    
    # 칼로리를 기준으로 내림차순 정렬
    sorted_menus = sorted(menu_calories.items(), key=lambda item: item[1], reverse=True)
    
    # 결과 출력
    result_str = " > ".join([item[0] for item in sorted_menus])
    print(f"결과: {result_str}")
    for menu, kcal in sorted_menus:
        print(f"  - {menu}: {kcal} kcal")
        
    print("-" * 20)


def solve_q5(df):
    """
    Solves Quest 5: February diet optimization challenge.
    2월 한 달간의 최적 식단 조합 찾기
    """
    print("--- 5번 문제 풀이 ---")
    
    # 2월 데이터 필터링
    feb_df = df[df['date'].dt.month == 2].copy()
    
    # 분석 대상 코너 필터링
    target_corners = [
        '한식A', '한식B', '양식', '팝업A', '팝업B', '샐러드', '비건',
        '라이스&누들', '버거&델리'
    ]
    feb_df = feb_df[feb_df['corner'].isin(target_corners)]
    
    # 칼로리가 없는 데이터는 0으로 처리
    feb_df['calories'] = feb_df['calories'].fillna(0)

    results = []
    
    # 2월의 모든 날짜에 대해 반복
    for day in sorted(feb_df['date'].unique()):
        day_df = feb_df[feb_df['date'] == day]
        day_str = pd.to_datetime(day).strftime('%Y-%m-%d')
        
        # 금요일 처리
        if pd.to_datetime(day).day_of_week == 4: # Friday
            lunch_df = day_df[day_df['meal_type'] == '중식']
            if not lunch_df.empty:
                # 칼로리가 가장 낮은 중식 코너 찾기
                best_lunch = lunch_df.loc[lunch_df['calories'].idxmin()]
                results.append({"id": day_str, "lunch": best_lunch['corner']})
            continue

        # 월-목요일 처리
        lunch_df = day_df[day_df['meal_type'] == '중식']
        dinner_df = day_df[day_df['meal_type'] == '석식']
        
        best_combo = None
        min_diff = float('inf')

        # 가능한 모든 중식-석식 조합을 확인
        for _, lunch in lunch_df.iterrows():
            for _, dinner in dinner_df.iterrows():
                total_calories = lunch['calories'] + dinner['calories']
                diff = abs(total_calories - 1550)
                
                if diff < min_diff:
                    min_diff = diff
                    best_combo = {"id": day_str, "lunch": lunch['corner'], "dinner": dinner['corner']}
        
        if best_combo:
            results.append(best_combo)

    # 결과(JSON 형식) 출력
    import json
    print("결과:")
    # pretty print
    print(json.dumps(results, indent=2, ensure_ascii=False))
    
    print("-" * 20)


if __name__ == '__main__':
    try:
        df = pd.read_csv('menu_data.csv', parse_dates=['date'])
    except FileNotFoundError:
        print("에러: 'menu_data.csv' 파일을 찾을 수 없습니다. 'extract_menu.py'를 먼저 실행해주세요.")
        exit()
        
    solve_q1(df)
    solve_q2(df)
    solve_q3(df)
    solve_q4(df)
    solve_q5(df)
