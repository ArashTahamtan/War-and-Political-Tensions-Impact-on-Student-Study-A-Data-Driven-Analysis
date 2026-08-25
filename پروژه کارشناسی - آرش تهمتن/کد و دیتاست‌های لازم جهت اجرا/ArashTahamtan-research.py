import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from bidi.algorithm import get_display
import arabic_reshaper


df = pd.read_csv("تاثیر جنگ و تنش_های سیاسی بر میزان و کیفیت مطالعه دانشجویان (2).csv")

#change the name of columns to English abbreviation
df = df.rename(columns={

"شناسه پاسخ دهنده": "id",
"مقطع تحصیلی شما چیست؟": "degree",
"رشته شما در کدام گروه قرار می‌گیرد؟": "field_group",
"جنسیت شما چیست؟": "gender",
"آیا در کنار تحصیل مشغول به کار هم هستید؟": "working",

"به‌طور میانگین، قبل از شدت گرفتن جنگ/تنش‌های سیاسی، در روز چند ساعت مطالعه (درسی یا دانشگاهی) داشتید؟": "study_before",

"سطح تمرکز خود هنگام مطالعه را قبل از شدت گرفتن تنش‌های سیاسی/جنگ چگونه ارزیابی می‌کنید؟": "focus_before",

"قبل از شدت گرفتن جنگ/تنش‌های سیاسی، انگیزه شما برای مطالعه و پیشرفت تحصیلی چقدر بود؟": "motivation_before",

"در شرایط فعلی و با وجود تنش‌های سیاسی/جنگ، به‌طور میانگین در روز چند ساعت مطالعه دارید؟": "study_now",

"به‌طور کلی، احساس می‌کنید ساعات مطالعه شما نسبت به قبل از این شرایط چگونه تغییر کرده است؟": "study_change",

"در شرایط فعلی، سطح تمرکز خود هنگام مطالعه را چگونه ارزیابی می‌کنید؟": "focus_now",

"در شرایط فعلی، انگیزه شما برای مطالعه و پیشرفت تحصیلی در چه سطحی است؟": "motivation_now",

"به‌طور کلی، فکر می‌کنید تنش‌های سیاسی/جنگ چه تأثیری بر وضعیت مطالعه شما داشته است؟": "overall_effect",

"در طول روز، به‌طور معمول چند ساعت اخبار و شبکه‌های اجتماعی مرتبط با جنگ/تنش‌های سیاسی را دنبال می‌کنید؟": "news_hours",

"در این دوره، میزان اضطراب و نگرانی خود را چقدر احساس می‌کنید؟": "anxiety",

"در کدام جنبه از فعالیت‌های تحصیلی خود بیشترین تأثیر منفی را از این شرایط تجربه کرده‌اید؟": "most_affected"

})

# saving new dataset with English columns
df.to_csv("dataset_clean_columns.csv", index=False, encoding="utf-8-sig")



""" CLEANING DATA SECTION """

df = pd.read_csv("dataset_clean_columns.csv", encoding="utf-8")

print("Initial rows:", len(df))

# remove empty rows
df = df.dropna(how="all")
df = df.dropna(subset=["id"])

# remove duplicate ids
before = len(df)
df = df.drop_duplicates(subset=["id"])
print("Removed duplicate ids:", before - len(df))

# strip spaces from column names
df.columns = df.columns.str.strip()


# standardize text
text_cols = [
"degree","field_group","gender","working",
"study_before","focus_before","motivation_before",
"study_now","study_change","focus_now","motivation_now",
"overall_effect","news_hours","anxiety","most_affected"
]

for col in text_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()


# straight lining: برای اینکه داده هایی را که سرسری و بی دقت پر شده اند  را شناسایی و پاک کنیم
key_cols = [
"focus_before",
"motivation_before",
"focus_now",
"motivation_now",
"anxiety"
]

def straight_line(row):
    vals = row[key_cols].dropna().tolist()
    return len(vals) >= 4 and len(set(vals)) == 1

before = len(df)
df = df[~df.apply(straight_line, axis=1)]
print("Removed straight-lining:", before - len(df))


# logical consistency: در این مرحله اگر رابطه منطقی میان پاسخ های فردی وجود نداشت، آن را شناسایی و حذف میکنیم
if "study_change" in df.columns and "study_now" in df.columns:

    mask = (
        df["study_change"].astype(str).str.contains("خیلی کمتر", na=False) &
        df["study_now"].astype(str).str.contains("بیش از ۶", na=False)
    )

    before = len(df)
    df = df[~mask]
    print("Removed logical inconsistencies:", before - len(df))




#printing final clear dataset rows
print("Final rows:", len(df))

#saving final cleaned dataset
df.to_csv("final_cleaned_dataset.csv", index=False, encoding="utf-8-sig")

print("Saved: final_cleaned_dataset.csv")



""" ANALYSIS SECTION """


# Persian text recognition
def fa(text):
    if isinstance(text,str):
        return get_display(arabic_reshaper.reshape(text))
    return text


# Load cleaned dataset
df = pd.read_csv("final_cleaned_dataset.csv", encoding="utf-8-sig")
df.columns = df.columns.str.strip()


#Persian columns for seaborn
persian_cols = [
"anxiety",
"focus_now",
"study_now",
"news_hours",
"study_change",
"overall_effect",
"gender",
"working"
]

for col in persian_cols:
    if col in df.columns:
        df[col+"_fa"] = df[col].apply(fa)



#chart Style
sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "Tahoma"
plt.rcParams["figure.figsize"] = (9,6)


# Category orders
study_order = ["کمتر از ۱ ساعت","۱ تا ۲ ساعت","۲ تا ۴ ساعت","۴ تا ۶ ساعت","بیش از ۶ ساعت"]
study_now_order = ["کمتر از ۱ ساعت","بین ۱ تا ۲ ساعت","بین ۲ تا ۴ ساعت","بین ۴ تا ۶ ساعت","بیش از ۶ ساعت"]

focus_order = ["بسیار پایین","پایین","متوسط","خوب","بسیار خوب"]

change_order = [
"خیلی کمتر شده است",
"تا حدی کمتر شده است",
"تغییری نکرده است",
"تا حدی بیشتر شده است"
]

# helper
def save(name):
    plt.tight_layout()
    plt.savefig(name, dpi=300)
    plt.show()



#CHARTS:

#configuration of seaborn chart theme
sns.set_theme(
    style="whitegrid",
    font="Tahoma"
)


# -
# 1- Study before vs after
# -

before = df["study_before"].value_counts().reindex(study_order,fill_value=0)
after = df["study_now"].value_counts().reindex(study_now_order,fill_value=0)

study_df = pd.DataFrame({fa("قبل"):before.values,fa("بعد"):after.values},index=study_order)

ax = study_df.plot(kind="bar",color = ["#2ecc71", "#e74c3c"])

ax.set_title(fa("مقایسه ساعات مطالعه قبل و بعد از افزایش تنش‌های سیاسی"))
ax.set_xlabel(fa("ساعات مطالعه"))
ax.set_ylabel(fa("تعداد دانشجویان"))

ax.set_xticklabels([fa(x) for x in study_order],rotation=0)

save("plot1_study_before_after.png")

# -
# 2 Study change
# -

change = df["study_change"].value_counts().reindex(change_order)

plt.figure()

sns.barplot(
    x=[fa(x) for x in change.index],
    y=change.values,
    palette=sns.color_palette("viridis")
)

plt.title(fa("ادراک دانشجویان از تغییر ساعات مطالعه"))
plt.xlabel(fa("میزان تغییر"))
plt.ylabel(fa("تعداد"))

save("plot2_study_change.png")

# -
# 3 Focus before vs after
# -

fb = df["focus_before"].value_counts().reindex(focus_order)
fn = df["focus_now"].value_counts().reindex(focus_order)

focus_df = pd.DataFrame({fa("قبل"):fb,fa("بعد"):fn})

ax = focus_df.plot(
    kind="bar",
    color=["#2ecc71", "#e74c3c"]
)

ax.set_title(fa("مقایسه سطح تمرکز قبل و بعد"))
ax.set_xlabel(fa("سطح تمرکز"))
ax.set_ylabel(fa("تعداد"))

ax.set_xticklabels([fa(x) for x in focus_order],rotation=0)

save("plot3_focus.png")


# -
# 4 Motivation
# -
mb = df["motivation_before"].value_counts()
mn = df["motivation_now"].value_counts()

mot_df = pd.concat([mb,mn],axis=1)
mot_df.columns=[fa("قبل"),fa("بعد")]

ax = mot_df.plot(kind="bar",color=["#2ecc71", "#e74c3c"])

ax.set_title(fa("مقایسه انگیزه مطالعه قبل و بعد"))
ax.set_xlabel(fa("سطح انگیزه"))
ax.set_ylabel(fa("تعداد"))

ax.set_xticklabels([fa(x.get_text()) for x in ax.get_xticklabels()],rotation=0)

save("plot4_motivation.png")

# -
# 5 Anxiety vs focus
# -

plt.figure()

sns.countplot(
data=df,
x="anxiety_fa",
hue="focus_now_fa",
palette="mako"
)

plt.title(fa("رابطه اضطراب با تمرکز فعلی"))
plt.xlabel(fa("سطح اضطراب"))
plt.ylabel(fa("تعداد"))

save("plot5_anxiety_focus.png")


# -
# 6 Anxiety vs study
# -

plt.figure()

sns.countplot(
data=df,
x="anxiety_fa",
hue="study_now_fa",
palette="mako"
)

plt.title(fa("رابطه اضطراب با ساعات مطالعه فعلی"))
plt.xlabel(fa("سطح اضطراب"))
plt.ylabel(fa("تعداد"))

save("plot6_anxiety_study.png")


# -
# 7 News consumption
# -

news = df["news_hours"].value_counts()

plt.figure()

sns.barplot(
x=[fa(x) for x in news.index],
y=news.values,
palette="crest"
)

plt.title(fa("میزان دنبال کردن اخبار و شبکه‌های اجتماعی"))
plt.xlabel(fa("زمان در روز"))
plt.ylabel(fa("تعداد"))

save("plot7_news.png")

# -
# 8 News vs study change
# -

plt.figure()

sns.countplot(
data=df,
x="news_hours_fa",
hue="study_change_fa",
palette="Spectral"
)

plt.title(fa("رابطه دنبال کردن اخبار با کاهش مطالعه"))
plt.xlabel(fa("میزان دنبال کردن اخبار"))
plt.ylabel(fa("تعداد"))

save("plot8_news_study.png")


# -
# 9 Most affected
# -

affected = df["most_affected"].value_counts()

plt.figure()

sns.barplot(
x=affected.values,
y=[fa(x) for x in affected.index],
palette="Set2"
)

plt.title(fa("بیشترین جنبه آسیب دیده در تحصیل"))
plt.xlabel(fa("تعداد"))
plt.ylabel(fa("جنبه تحصیلی"))

save("plot9_most_affected.png")

# -
# 10 Gender effect
# -

plt.figure()

sns.countplot(
data=df,
x="overall_effect_fa",
hue="gender_fa",
palette="Dark2"
)

plt.title(fa("مقایسه تاثیر تنش‌ها بر خانم‌ها و آقایان"))
plt.xlabel(fa("میزان تاثیر"))
plt.ylabel(fa("تعداد"))

save("plot10_gender.png")


# -
# 11 Working effect
# -

plt.figure()

sns.countplot(
data=df,
x="overall_effect_fa",
hue="working_fa",
palette="Dark2"
)

plt.title(fa("اثر کلی تنش‌ها بر اساس وضعیت اشتغال"))
plt.xlabel(fa("میزان تاثیر"))
plt.ylabel(fa("تعداد"))

save("plot11_working.png")