"""Build the short report as a separate PDF using published results and figures."""
import csv
from io import BytesIO
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader, PdfWriter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
long=PdfReader(HERE/'Flight_Delay_Project_Report.pdf')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='Headline',fontName='Times-Bold',fontSize=28,leading=31,textColor='#184e53',spaceAfter=12))
story=[]
def para(text,style='BodyText'):
    story.extend([Paragraph(text,styles[style]),Spacer(1,7)])
def table(rows,widths):
    t=Table([[Paragraph(str(x),styles['BodyText']) for x in r] for r in rows],colWidths=widths,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#cce3df')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#eff4f3')]),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story.extend([t,Spacer(1,6)])
para('Will this flight leave late?', 'Headline')
para('A two-hour departure-delay forecast for Atlanta, Chicago O’Hare and Los Angeles','Heading2')
para('Using 795,125 operated flights in 2025, we estimated whether each flight would leave its gate at least 15 minutes late. A two-hour lead gives an operations team time to review a flight while allowing current local weather and earlier departures to inform the forecast.')
para('XGBoost reached mean validation average precision (AP) of 0.4011, versus 0.2020 for the majority baseline. The frozen model scored 0.5391 AP and 0.7090 ROC-AUC in December. December had a higher late rate, 29.83%, which matters when comparing AP across periods.')
para('Report guide','Heading2')
table([['Marking section','Evidence','Pages'],['1. EDA and preprocessing','Cohort, missing data, time splits and the 35-input audit','2–5, 7'],['2. Model benchmarking','Eleven models, tuning, PCA and final holdout scores','6, 14'],['3. Additional analysis and visualization','B · prediction quality, C · efficiency, E · error analysis. Supplementary checkpoint ablation.','7–13'],['4. Project development and UI','Working risk explorer and results dashboard','15'],['5. Individual viva','Design decisions and limitations for discussion','15']],[160,252,66])
para('Sources and dataset choice','Heading2')
para('We downloaded BTS reporting-carrier flight records and Iowa Environmental Mesonet airport reports on November 25, 2026. BTS lets us verify the target and reconstruct historical departure activity directly. The Atlanta Aeolus pilot achieved 0.493 AP versus 0.478 for BTS in a different year. Direct provenance and checkpoint auditing motivated the BTS choice.')
para('The federal catalogue lists US government works terms for BTS carrier on-time data. IEM states its materials are public domain. <link href="https://catalog.data.gov/dataset/performance-321c9">BTS catalogue</link> · <link href="https://mesonet.agron.iastate.edu/disclaimer.php">IEM usage terms</link> · <link href="https://github.com/harshith-raj-06/flight-delay-dataset">Project repository</link>')
story.append(PageBreak())
para('Model benchmarking','Headline')
para('Tune by AP on folds 1–2, then score locked configurations on folds 3–4 with seeds 11, 23 and 42. Values are the mean and sample standard deviation of six evaluations. Seeds within a fold score the same flights.')
scores=sorted(csv.DictReader((HERE/'benchmark.csv').open()),key=lambda r:-float(r['ap']))
def pm(r,k):return f"{float(r[k]):.4f} ± {float(r[k+'_sd']):.4f}"
table([['Model','ROC-AUC ± SD','AP ± SD']]+[[r['model'].replace('_',' '),pm(r,'auc'),pm(r,'ap')] for r in scores],[175,152,152])
para('What extra model complexity bought','Heading2')
para('The five leading models spanned 0.0045 ROC-AUC. XGBoost used 400 trees at learning rate 0.035. Random forest used 150 trees, maximum depth 20 and a minimum leaf size of 25. The decision tree selected depth 16, minimum leaf size 500 and zero additional cost-complexity pruning. These choices maximised tuning AP under the search protocol.')
para('PCA kept 31 of 76 encoded dimensions in both reporting folds and preserved 95.57% of input variance. Logistic regression scored 0.3692 AP using all dimensions and 0.3544 with PCA. Directions that explain little feature variance can still carry information about delay.')
im=Image(str(ROOT/'results/pca_logistic_regression/pca_variance.png'));ratio=im.drawHeight/im.drawWidth;im.drawWidth=min(240,155/ratio);im.drawHeight=im.drawWidth*ratio;story.append(im)
story.append(PageBreak())
para('Project development and UI','Headline')
para('The flight explorer runs the fitted development XGBoost pipeline. Select an airport, local date and scheduled flight to see its estimated probability of a delay of at least 15 minutes. The reveal control compares the prediction with the observed departure. The results dashboard also exposes benchmark metrics and graded analyses by model, fold and subgroup.')
im=Image(str(ROOT/'site/screenshots/explorer-1440.png'));im.drawHeight=im.drawHeight*450/im.drawWidth;im.drawWidth=450;story.append(im)
para('Individual viva: decisions and limitations','Heading2')
para('<b>Which delay observations were available?</b> Only earlier departures at the same airport can contribute to the prior-hour features. Weather report time proxies for real-world availability. The live-history convention also allows earlier December departures once observed.')
para('<b>What generalises?</b> The demonstration uses an all-development refit. Held-out fold predictions supply the development performance evidence. Earlier prototypes examined parts of the validation timeline. Three airports, one year and two reporting periods limit claims about new airports or seasons.')
para('<b>Why inspect errors as well as AP?</b> A ten-percent review budget caught many more evening than morning delays. Distinguish a ranking metric, a probability estimate and a capacity-based alert decision when interpreting any individual result.')
para('Reproduce with the repository’s site/README.md and project_analysis/README.md. <link href="https://github.com/harshith-raj-06/flight-delay-dataset">GitHub repository</link>')
mem=BytesIO()
SimpleDocTemplate(mem,pagesize=A4,leftMargin=46,rightMargin=46,topMargin=38,bottomMargin=42).build(story)
short=PdfReader(mem)
assert len(short.pages)==3
order=[(short,1),(long,3),(long,4),(long,5),(long,6),(short,2),(long,11),(long,17),(long,14),(long,15),(long,16),(long,19),(long,18),(long,22),(short,3)]
writer=PdfWriter()
for i,(src,n) in enumerate(order,1):
    page=writer.add_page(src.pages[n-1])
    w,h=float(page.mediabox.width),float(page.mediabox.height)
    overlay=BytesIO();c=Canvas(overlay,pagesize=(w,h))
    if src is long and n in [3,4,5,6]:
        c.setFillColor(colors.white);c.rect(0,0,w,35,fill=1,stroke=0)
    c.setFillColor(colors.HexColor('#365e61'));c.setFont('Helvetica',8);c.drawString(42,12,'Flight departure delay   /   Concise report');c.drawRightString(w-42,12,f'{i} / 15');c.save()
    page.merge_page(PdfReader(overlay).pages[0])
for page,label in [(1,'Study and rubric guide'),(2,'1. EDA and preprocessing'),(6,'2. Model benchmarking'),(7,'3B. Prediction visualization'),(9,'3C. Efficiency'),(11,'3E. Error analysis'),(13,'Feature ablation'),(14,'Final holdout'),(15,'4. UI and 5. Viva')]:
    writer.add_outline_item(label,page-1)
writer.add_metadata({'/Title':'Flight departure delay | Concise project report'})
writer.write(HERE/'Flight_Delay_Concise_Report.pdf')
