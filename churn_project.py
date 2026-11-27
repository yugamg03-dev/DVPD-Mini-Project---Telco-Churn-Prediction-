import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, ConfusionMatrixDisplay
)

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image,
    PageBreak, HRFlowable
)

CSV = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
OUT = 'Yugam_Gupta_E4_Churn_Project.pdf'
FIG = 'yugam_churn_figures'

os.makedirs(FIG, exist_ok=True)

# -------------------- Load and inspect data --------------------

df = pd.read_csv(CSV)
original_shape = df.shape
missing_before = df.isna().sum()

# Convert TotalCharges into numeric format
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'], errors='coerce'
)

blank_total = int(df['TotalCharges'].isna().sum())

# Fill blank TotalCharges for customers with zero tenure
df.loc[
    df['TotalCharges'].isna() & (df['tenure'] == 0),
    'TotalCharges'
] = 0

# Remove any remaining missing values
df = df.dropna(subset=['TotalCharges']).copy()

# Remove customer ID
df = df.drop(columns=['customerID'])

# Target and predictors
y = (df.pop('Churn') == 'Yes').astype(int)

# Encode binary Yes/No columns
for col in df.select_dtypes(include='object').columns:
    vals = set(df[col].dropna().unique())

    if vals <= {'Yes', 'No'}:
        df[col] = df[col].map({
            'No': 0,
            'Yes': 1
        })

# One-hot encode categorical variables
X = pd.get_dummies(df, drop_first=True, dtype=int)

# -------------------- Train and test model --------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = DecisionTreeClassifier(
    max_depth=4,
    min_samples_leaf=50,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

cm = confusion_matrix(
    y_test, pred, labels=[0, 1]
)

acc = accuracy_score(y_test, pred)

prec = precision_score(
    y_test, pred, zero_division=0
)

rec = recall_score(
    y_test, pred, zero_division=0
)

tn, fp, fn, tp = cm.ravel()

# -------------------- Summaries --------------------

base_rate = y.mean() * 100

contract_rates = (
    pd.DataFrame({
        'Contract': df['Contract'],
        'Churn': y
    })
    .groupby('Contract')['Churn']
    .mean()
    .reindex([
        'Month-to-month',
        'One year',
        'Two year'
    ])
)

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

importance = importance[importance > 0]

top_features = importance.head(8)

# -------------------- Plotting --------------------

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False
})

# 1. Churn by contract type

fig, ax = plt.subplots(figsize=(7.2, 3.7))

labels = [
    'Month-to-month',
    'One year',
    'Two year'
]

vals = contract_rates.values * 100

bars = ax.barh(
    labels[::-1],
    vals[::-1],
    color=['#2a9d8f', '#457b9d', '#e76f51'][::-1],
    edgecolor='white'
)

for b, v in zip(bars, vals[::-1]):
    ax.text(
        v + 0.8,
        b.get_y() + b.get_height()/2,
        f'{v:.1f}%',
        va='center',
        fontweight='bold'
    )

ax.set_xlim(0, max(vals)*1.22)
ax.set_xlabel('Customers who churned (%)')
ax.set_title(
    'Churn Rate by Contract Type',
    fontweight='bold'
)
ax.grid(axis='x', alpha=.25)

fig.tight_layout()
fig.savefig(
    f'{FIG}/01_contract_churn.png',
    dpi=240,
    bbox_inches='tight'
)
plt.close(fig)

# 2. Decision tree

fig, ax = plt.subplots(figsize=(16, 8))

plot_tree(
    model,
    feature_names=list(X.columns),
    class_names=['Stays', 'Churns'],
    filled=True,
    rounded=True,
    proportion=True,
    impurity=False,
    fontsize=7,
    ax=ax
)

ax.set_title(
    'Explainable Decision Tree (Maximum Depth = 4)',
    fontweight='bold',
    pad=14
)

fig.tight_layout()
fig.savefig(
    f'{FIG}/02_decision_tree.png',
    dpi=240,
    bbox_inches='tight'
)
plt.close(fig)

# 3. Feature importance

imp = top_features.sort_values()

fig, ax = plt.subplots(figsize=(7.2, 4.2))

bar_colors = plt.cm.viridis(
    np.linspace(.25, .85, len(imp))
)

bars = ax.barh(
    imp.index,
    imp.values*100,
    color=bar_colors
)

for b, v in zip(bars, imp.values*100):
    ax.text(
        v + 0.4,
        b.get_y() + b.get_height()/2,
        f'{v:.1f}%',
        va='center'
    )

ax.set_xlim(0, max(imp.values*100)*1.22)
ax.set_xlabel(
    "Share of the tree's feature importance (%)"
)
ax.set_title(
    'Most Important Features',
    fontweight='bold'
)
ax.grid(axis='x', alpha=.25)

fig.tight_layout()
fig.savefig(
    f'{FIG}/03_feature_importance.png',
    dpi=240,
    bbox_inches='tight'
)
plt.close(fig)

# 4. Confusion matrix

fig, ax = plt.subplots(figsize=(5.6, 4.5))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Stayed', 'Churned']
)

disp.plot(
    ax=ax,
    cmap='Blues',
    colorbar=False,
    values_format='d'
)

ax.set_title(
    'Confusion Matrix – Test Data',
    fontweight='bold'
)

fig.tight_layout()
fig.savefig(
    f'{FIG}/04_confusion_matrix.png',
    dpi=240,
    bbox_inches='tight'
)
plt.close(fig)

# 5. Churn rate by customer tenure

tenure_bins = pd.cut(
    df['tenure'],
    bins=[-1, 12, 24, 48, 72],
    labels=['0–12', '13–24', '25–48', '49–72']
)

tenure_rates = (
    pd.DataFrame({
        'Tenure group': tenure_bins,
        'Churn': y
    })
    .groupby(
        'Tenure group',
        observed=False
    )['Churn']
    .mean() * 100
)

fig, ax = plt.subplots(figsize=(7.2, 3.6))

bars = ax.bar(
    tenure_rates.index.astype(str),
    tenure_rates.values,
    color='#6a4c93'
)

for b, v in zip(bars, tenure_rates.values):
    ax.text(
        b.get_x() + b.get_width()/2,
        v + 0.8,
        f'{v:.1f}%',
        ha='center',
        fontweight='bold'
    )

ax.set_ylim(0, max(tenure_rates.values)*1.2)
ax.set_xlabel('Customer tenure (months)')
ax.set_ylabel('Churn rate (%)')
ax.set_title(
    'Churn Rate by Customer Tenure',
    fontweight='bold'
)
ax.grid(axis='y', alpha=.25)

fig.tight_layout()
fig.savefig(
    f'{FIG}/05_tenure_churn.png',
    dpi=240,
    bbox_inches='tight'
)
plt.close(fig)

# -------------------- Report PDF --------------------

styles = getSampleStyleSheet()

styles.add(
    ParagraphStyle(
        name='Title2',
        parent=styles['Title'],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#17324d'),
        spaceAfter=5
    )
)

styles.add(
    ParagraphStyle(
        name='H',
        parent=styles['Heading2'],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor('#1d5d78'),
        spaceBefore=8,
        spaceAfter=5
    )
)

styles.add(
    ParagraphStyle(
        name='Body2',
        parent=styles['BodyText'],
        fontSize=9.5,
        leading=13,
        spaceAfter=5
    )
)

styles.add(
    ParagraphStyle(
        name='Small2',
        parent=styles['BodyText'],
        fontSize=8,
        leading=10,
        textColor=colors.HexColor('#555555')
    )
)

styles.add(
    ParagraphStyle(
        name='Caption2',
        parent=styles['BodyText'],
        fontSize=9,
        leading=12,
        spaceBefore=3,
        spaceAfter=7
    )
)


def img(path, width=165*mm):
    from PIL import Image as PILImage

    im = PILImage.open(path)
    w, h = im.size

    return Image(
        path,
        width=width,
        height=width*h/w
    )


def footer(canvas, doc):
    canvas.saveState()

    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(colors.grey)

    canvas.drawString(
        20*mm,
        10*mm,
        'Yugam Gupta | 25103183 | CSE-3B'
    )

    canvas.drawRightString(
        190*mm,
        10*mm,
        f'Page {doc.page}'
    )

    canvas.restoreState()


story = []

story += [
    Paragraph(
        'Yugam Gupta<br/>25103183<br/>'
        'Data Visualization for Product Design',
        styles['Body2']
    ),
    Spacer(1, 7),

    Paragraph(
        'Explainable Decision Tree: Telco Customer Churn',
        styles['Title2']
    ),

    Paragraph(
        'Mini Project – E4 | CSDC0207 | Dr. Pranjal',
        styles['Body2']
    ),

    HRFlowable(
        width='100%',
        thickness=1,
        color=colors.HexColor('#78909c')
    )
]

story += [
    Paragraph(
        '1. Question and Data',
        styles['H']
    ),

    Paragraph(
        '<b>Product question:</b> Which customers are more likely '
        'to leave the telecom service, and what simple rules can '
        'help the company identify them?',
        styles['Body2']
    ),

    Paragraph(
        '<b>Data source:</b> IBM Sample Telco Customer Churn '
        'dataset, supplied as '
        'WA_Fn-UseC_-Telco-Customer-Churn.csv. The dataset '
        'contains 7,043 customer records and 21 columns. '
        'The target variable is Churn (Yes/No).',
        styles['Body2']
    ),

    Paragraph(
        f'<b>Target distribution:</b> '
        f'{int((y==0).sum()):,} customers stayed and '
        f'{int((y==1).sum()):,} churned. '
        f'The churn rate is {base_rate:.1f}%.',
        styles['Body2']
    ),

    Paragraph(
        '2. Data Preprocessing',
        styles['H']
    ),

    Paragraph(
        f'• <b>Missing values:</b> TotalCharges was stored as text '
        f'and {blank_total} blank entries were converted to missing '
        f'values. These correspond to customers with zero tenure, '
        f'so they were set to 0. <br/>'
        '• <b>Identifier:</b> customerID was removed because it '
        'identifies a customer but does not describe behaviour. '
        '<br/>'
        '• <b>Outliers:</b> Extreme values were retained. Decision '
        'trees split at thresholds and are less sensitive to extreme '
        'numerical values than distance-based methods. <br/>'
        '• <b>Scaling:</b> Not applied because decision trees do not '
        'depend on distance calculations. <br/>'
        '• <b>Encoding:</b> Yes/No variables were mapped to 0/1 and '
        'other categorical variables were one-hot encoded. <br/>'
        '• <b>Model:</b> An 80/20 stratified train-test split was '
        'used with random_state=42. A decision tree with maximum '
        'depth 4, minimum 50 samples per leaf and balanced class '
        'weights was trained.',
        styles['Body2']
    ),

    Paragraph(
        '3. Visualizations and Insights',
        styles['H']
    ),

    Paragraph(
        'Chart 1: Churn Rate by Contract Type',
        styles['Body2']
    ),

    img(
        f'{FIG}/01_contract_churn.png',
        145*mm
    ),

    Paragraph(
        f'<b>Takeaway:</b> Churn rates are '
        f'{contract_rates["Month-to-month"]*100:.1f}% for '
        f'month-to-month, '
        f'{contract_rates["One year"]*100:.1f}% for one-year and '
        f'{contract_rates["Two year"]*100:.1f}% for two-year '
        f'contracts. Contract type is strongly associated with '
        f'churn in this dataset.',
        styles['Caption2']
    ),

    Paragraph(
        'Chart 2: Decision Tree',
        styles['Body2']
    ),

    img(
        f'{FIG}/02_decision_tree.png',
        170*mm
    ),

    Paragraph(
        'Takeaway: Each path from the root to a leaf forms an '
        'if-then rule. The tree is kept shallow so that the rules '
        'can be inspected and explained to a product team.',
        styles['Caption2']
    ),

    PageBreak(),

    Paragraph(
        'Chart 3: Feature Importance',
        styles['Body2']
    ),

    img(
        f'{FIG}/03_feature_importance.png',
        145*mm
    ),

    Paragraph(
        f'<b>Takeaway:</b> The most important features for this '
        f'fitted tree are {", ".join(top_features.head(3).index)}. '
        'Feature importance describes which variables the model '
        'used for its splits; it does not prove that these variables '
        'cause churn.',
        styles['Caption2']
    ),

    Paragraph(
        'Chart 4: Confusion Matrix',
        styles['Body2']
    ),

    img(
        f'{FIG}/04_confusion_matrix.png',
        105*mm
    ),

    Paragraph(
        f'<b>Test results:</b> Accuracy = {acc*100:.1f}%, '
        f'precision = {prec*100:.1f}%, and recall = '
        f'{rec*100:.1f}%. The model correctly identified '
        f'{tp} churners and {tn} non-churners, while it produced '
        f'{fp} false alarms and missed {fn} churners. Precision '
        'and recall are included because accuracy alone can hide '
        'errors on the smaller churn class.',
        styles['Caption2']
    ),

    Paragraph(
        'Chart 5: Churn Rate by Customer Tenure',
        styles['Body2']
    ),

    img(
        f'{FIG}/05_tenure_churn.png',
        145*mm
    ),

    Paragraph(
        'Takeaway: Comparing tenure groups helps identify whether '
        'churn is concentrated among newer or longer-standing '
        'customers. This is a descriptive association, not proof '
        'of a cause.',
        styles['Caption2']
    ),

    Paragraph(
        '4. Conclusion',
        styles['H']
    ),

    Paragraph(
        'The decision tree provides an understandable way to '
        'identify customer groups with different churn risks. '
        'The contract and tenure charts help the product team '
        'explore where retention efforts may be useful. The model '
        'should support, not replace, business judgement. A '
        'controlled experiment is needed before claiming that a '
        'retention offer or contract change will reduce churn.',
        styles['Body2']
    ),

    Paragraph(
        '5. Reproducibility',
        styles['H']
    ),

    Paragraph(
        'The analysis is reproducible using the Python script '
        '<b>yugam_churn_project.py</b> and the supplied CSV file. '
        'Install pandas, numpy, matplotlib, scikit-learn, reportlab '
        'and pillow, place both files in the same folder, and run: '
        '<b>python yugam_churn_project.py</b>. The script generates '
        'the PDF report and all chart images.',
        styles['Body2']
    ),

    PageBreak(),

    Paragraph(
        'One-Page Brief for Product Stakeholders',
        styles['Title2']
    ),

    Paragraph(
        'Who is more likely to leave, and what should the team do?',
        styles['Body2']
    ),

    Paragraph(
        'What we analysed',
        styles['H']
    ),

    Paragraph(
        f'We analysed {len(y):,} customer records and trained a '
        f'shallow decision tree to predict whether a customer would '
        f'leave. In the dataset, {base_rate:.1f}% of customers churned.',
        styles['Body2']
    ),

    Paragraph(
        'What the results mean',
        styles['H']
    ),

    Paragraph(
        f'The churn rate differs across contract types: '
        f'month-to-month {contract_rates["Month-to-month"]*100:.1f}%, '
        f'one-year {contract_rates["One year"]*100:.1f}%, and '
        f'two-year {contract_rates["Two year"]*100:.1f}%. '
        f'The fitted tree also highlights the features it uses '
        f'most often: {", ".join(top_features.head(3).index)}.',
        styles['Body2']
    ),

    Paragraph(
        'How reliable is the model?',
        styles['H']
    ),

    Paragraph(
        f'On the held-out test set, accuracy was {acc*100:.1f}%, '
        f'precision {prec*100:.1f}%, and recall {rec*100:.1f}%. '
        'Recall measures how many actual churners were identified; '
        'precision measures how many flagged customers actually churned.',
        styles['Body2']
    ),

    Paragraph(
        'Recommended next steps',
        styles['H']
    ),

    Paragraph(
        '1. Use the model to create a shortlist for further review, '
        'not to automatically make customer decisions.<br/>'
        '2. Design a small retention experiment for selected high-risk '
        'groups and compare outcomes with a control group.<br/>'
        '3. Monitor precision and recall over time and retrain the '
        'model when customer behaviour changes.',
        styles['Body2']
    ),

    Paragraph(
        'Important limitation',
        styles['H']
    ),

    Paragraph(
        'The analysis identifies patterns in historical data. '
        'It does not establish that contract type, tenure or another '
        'feature causes a customer to leave. The impact of any '
        'retention action must be tested separately.',
        styles['Body2']
    )
]

doc = SimpleDocTemplate(
    OUT,
    pagesize=A4,
    rightMargin=18*mm,
    leftMargin=18*mm,
    topMargin=16*mm,
    bottomMargin=18*mm,
    title='Explainable Decision Tree: Telco Customer Churn',
    author='Yugam Gupta'
)

doc.build(
    story,
    onFirstPage=footer,
    onLaterPages=footer
)

# -------------------- Final results --------------------

print('Rows:', len(y))
print('Features after encoding:', X.shape[1])
print('Train:', len(X_train))
print('Test:', len(X_test))

print('Churn rate:', round(base_rate, 2), '%')
print('Accuracy:', round(acc, 4))
print('Precision:', round(prec, 4))
print('Recall:', round(rec, 4))

print(
    'Confusion matrix [[TN, FP], [FN, TP]]:\n',
    cm
)

print('Top features:\n', top_features.head(8))
print('Created:', OUT)