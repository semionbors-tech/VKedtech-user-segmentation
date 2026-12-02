import pandas as pd
import os
import glob


print("Загружаем данные о школах и олимпиадах...")

schools = pd.read_csv('schools.csv') 


schools.columns = schools.columns.str.strip()


if 'Населённого пункт' in schools.columns:
    schools = schools.rename(columns={'Населённого пункт': 'Населённый пункт'})

olymps = pd.read_csv('olymps.csv', sep=';')

# 2. СБОР ДАННЫХ ИЗ ПАПКИ С РЕЗУЛЬТАТАМИ 
print("Собираем результаты из папки olymps_results...")
all_results = []

result_files = glob.glob('olymps_results/*.csv')

for file in result_files:
    
    df = pd.read_csv(file)
    
    # Самое важное: расшифровываем "Код доступа"
    # Формат: 18181/sch_2/10/5wzqwz36 (id_работы/код_школы/класс/рандом)
    # Разделяем строку по слэшу (/) и берем нужные части
    split_codes = df['Код доступа'].str.split('/', expand=True)
    df['id_work'] = split_codes[0]          # ID работы
    df['sch_oko'] = split_codes[1]          # Код школы
    df['class'] = split_codes[2]            # Класс
    
    # столбец с баллами для удобства 
    df = df.rename(columns={'Σ баллов': 'score'})
    
    
    all_results.append(df)


if all_results:
    results_df = pd.concat(all_results, ignore_index=True)
else:
    print("Ошибка: Не найдено файлов с результатами в папке olymps_results!")
    exit()

#MERGE DATA
print("Объединяем данные...")
# ID работ

olymps['id'] = olymps['id'].astype(str)
results_df['id_work'] = results_df['id_work'].astype(str)

merged = results_df.merge(schools, on='sch_oko', how='left')
merged = merged.merge(olymps, left_on='id_work', right_on='id', how='left')

#4. АНАЛИЗ

merged['passed'] = merged['score'] >= merged['min_result']

print("Формируем отчеты по регионам...")


if not os.path.exists('Reports'):
    os.makedirs('Reports')

# 
regions = merged['Регион'].dropna().unique()

for region in regions:
    # 
    region_data = merged[merged['Регион'] == region]
    
    # STATISTICS
    total_students = len(region_data)
    passed_students = region_data['passed'].sum()
    schools_count = region_data['sch_oko'].nunique()
    
    # GROUP BY
    school_stats = region_data.groupby(['Школа', 'Населённый пункт']).agg(
        Участников=('Код доступа', 'count'),
        Прошли_порог=('passed', 'sum'),
        Средний_балл=('score', 'mean')
    ).reset_index()
    
    # ROUNDING
    school_stats['Средний_балл'] = school_stats['Средний_балл'].round(2)
    
    # сводная таблица (метаданные отчета)
    summary = pd.DataFrame({
        'Показатель': ['Регион', 'Всего участников', 'Всего школ', 'Учеников прошло порог'],
        'Значение': [region, total_students, schools_count, passed_students]
    })

    
    safe_region_name = str(region).replace('/', '_').replace('\\', '_')
    file_path = f'Reports/Отчет_{safe_region_name}.xlsx'
    
    with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
        summary.to_excel(writer, sheet_name='Сводка', index=False)
        school_stats.to_excel(writer, sheet_name='Статистика по школам', index=False)

    print(f"Создан отчет: {file_path}")

print("Готово! Все отчеты лежат в папке 'Reports'.")