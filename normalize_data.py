# ========== IMPORTS ==========
import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np

# ========== DATA LOADING ==========
def load_data():
    """טוען את נתוני האבוקדו מהקובץ"""
    df = pd.read_csv('רגרסיה/Avocado-Dataset.csv', index_col=0)
    print(f"נטענו {len(df)} שורות נתונים")
    return df

# ========== DATA PREPARATION ==========
def prepare_data(df):
    """מכין את הנתונים לנרמול"""
    # עמודות נומריות לנרמול
    numeric_columns = ['AveragePrice', 'Total Volume', '4046', '4225', '4770', 
                       'Total Bags', 'Small Bags', 'Large Bags', 'XLarge Bags']
    
    # בדיקה שכל העמודות קיימות
    existing_columns = [col for col in numeric_columns if col in df.columns]
    print(f"עמודות נומריות שנמצאו: {existing_columns}")
    
    return df, existing_columns

# ========== NORMALIZATION ==========
def normalize_data(df, columns_to_normalize):
    """מנרמל את הנתונים באמצעות StandardScaler"""
    df_normalized = df.copy()
    
    # יצירת הנרמול
    scaler = StandardScaler()
    df_normalized[columns_to_normalize] = scaler.fit_transform(df[columns_to_normalize])
    
    print("הנתונים נורמלו בהצלחה!")
    return df_normalized, scaler

# ========== SAVE RESULTS ==========
def save_normalized_data(df_normalized):
    """שומר את הנתונים המנורמלים"""
    output_file = 'רגרסיה/Avocado-Dataset-Normalized.csv'
    df_normalized.to_csv(output_file)
    print(f"הקובץ המנורמל נשמר: {output_file}")

# ========== STATISTICS ==========
def show_statistics(df_original, df_normalized, columns):
    """מציג סטטיסטיקות השוואה"""
    print("\n=== סטטיסטיקות נתונים מקוריים ===")
    print(df_original[columns].describe())
    
    print("\n=== סטטיסטיקות נתונים מנורמלים ===")
    print(df_normalized[columns].describe())

# ========== MAIN EXECUTION ==========
def main():
    """פונקציה ראשית"""
    # טעינת נתונים
    df = load_data()
    
    # הכנת נתונים
    df, numeric_columns = prepare_data(df)
    
    # נרמול
    df_normalized, scaler = normalize_data(df, numeric_columns)
    
    # שמירה
    save_normalized_data(df_normalized)
    
    # סטטיסטיקות
    show_statistics(df, df_normalized, numeric_columns)

if __name__ == "__main__":
    main()