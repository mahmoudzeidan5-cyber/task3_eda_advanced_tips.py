import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

# تحميل الداتاسيت
tips = sns.load_dataset('tips')
print(tips.head())
print(tips.info())


# دالة Z-score لاكتشاف القيم الشاذة
def detect_outliers_zscore(data, column):
    mean = data[column].mean()
    std = data[column].std()
    z_scores = (data[column] - mean) / std
    outliers = data[(z_scores > 3) | (z_scores < -3)]
    return outliers

# دالة IQR (من تاسك 2)
def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers

# التطبيق على total_bill
zscore_outliers = detect_outliers_zscore(tips, 'total_bill')
iqr_outliers = detect_outliers_iqr(tips, 'total_bill')

print(f"عدد القيم الشاذة بطريقة Z-score: {len(zscore_outliers)}")
print(zscore_outliers[['total_bill']])

print(f"\nعدد القيم الشاذة بطريقة IQR: {len(iqr_outliers)}")
print(iqr_outliers[['total_bill']])

common = set(zscore_outliers.index) & set(iqr_outliers.index)
only_iqr = set(iqr_outliers.index) - set(zscore_outliers.index)
print(f"\nمشتركة بين الطريقتين: {len(common)}")
print(f"موجودة بـ IQR فقط: {len(only_iqr)}")


# Part 2

# Histogram + KDE لـ total_bill
plt.figure(figsize=(8,5))
sns.histplot(data=tips, x='total_bill', kde=True)
plt.title('توزيع قيمة الفاتورة (total_bill)')
plt.savefig('hist_total_bill_tips.png', dpi=150, bbox_inches='tight')
plt.show()

skew_total_bill = stats.skew(tips['total_bill'])
print(f"Skewness لـ total_bill: {skew_total_bill:.3f}")

# نفس الشي لعمود tip
plt.figure(figsize=(8,5))
sns.histplot(data=tips, x='tip', kde=True)
plt.title('توزيع قيمة الإكرامية (tip)')
plt.savefig('hist_tip_tips.png', dpi=150, bbox_inches='tight')
plt.show()

skew_tip = stats.skew(tips['tip'])
print(f"Skewness لـ tip: {skew_tip:.3f}")


# Part 3
corr_matrix = tips[['total_bill', 'tip', 'size']].corr()
print(corr_matrix)

plt.figure(figsize=(6,5))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('مصفوفة الارتباط بين المتغيرات الرقمية')
plt.savefig('heatmap_corr_tips.png', dpi=150, bbox_inches='tight')
plt.show()

tips['tip_percentage'] = (tips['tip'] / tips['total_bill']) * 100

grouped = tips.groupby(['day', 'time'])['tip_percentage'].mean().sort_values(ascending=False)
print(grouped)

# Boxplot بـ hue مزدوج (smoker + sex)
plt.figure(figsize=(9,6))
sns.boxplot(data=tips, x='smoker', y='tip_percentage', hue='sex')
plt.title('نسبة الإكرامية حسب التدخين والجنس')
plt.savefig('boxplot_tip_pct_smoker_sex.png', dpi=150, bbox_inches='tight')
plt.show()

# Part 4
report = f"""
تقرير تحليل استكشافي متقدم — داتاسيت Tips
==========================================

1. القيم الشاذة (Outliers)
---------------------------
- total_bill: {len(zscore_outliers)} قيمة شاذة بطريقة Z-score، مقابل {len(iqr_outliers)} بطريقة IQR.
- الفرق بين الطريقتين يعود لالتواء التوزيع (Skewness = {skew_total_bill:.2f})، ما يجعل IQR أكثر موثوقية هنا.

2. تحليل التوزيع
------------------
- total_bill: Skewness = {skew_total_bill:.2f} (التواء موجب متوسط).
- tip: Skewness = {skew_tip:.2f} (التواء موجب أوضح).
- كلا المتغيرين لهما ذيل طويل لجهة اليمين، أي أن أغلب الفواتير/الإكراميات منخفضة نسبياً مع وجود حالات إنفاق مرتفع نادرة.

3. العلاقات المتعددة
----------------------
- أقوى ارتباط: بين total_bill وtip (حوالي {corr_matrix.loc['total_bill','tip']:.2f}).
- أعلى توليفة يوم+وقت من ناحية نسبة الإكرامية: {grouped.idxmax()} بمتوسط {grouped.max():.1f}%.

4. التوصيات
-------------
1. مراجعة سياسة الخدمة للطاولات الكبيرة إذا أظهر التحليل أن نسبة الإكرامية تنخفض مع زيادة عدد الأشخاص (size).
2. التركيز التسويقي/التشغيلي على التوليفة {grouped.idxmax()} كونها الأعلى من ناحية رضا الزبائن المُترجم بنسبة الإكرامية.
3. عدم الاعتماد فقط على متوسط الفاتورة (Mean) عند تقييم أداء المطعم المالي، والاستعانة بالوسيط (Median) نظراً للالتواء الواضح بالبيانات.
"""
print(report)