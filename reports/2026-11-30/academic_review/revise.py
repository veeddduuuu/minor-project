from pathlib import Path
import json,re,copy,sys
from collections import Counter
from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_BREAK,WD_TAB_ALIGNMENT,WD_TAB_LEADER
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor,Color
import pypdfium2 as pdfium

ROOT=Path('/home/vedant/Projects/tree-classification');OUT=ROOT/'reports/2026-11-30';WORK=OUT/'academic_review'
SRC=OUT/'Tree Classification Project Analysis and Improvement Report.docx'
TARGET=OUT/'Tree Classification Academic Report.docx'
source=Document(SRC)
blocks=[]
for el in source.element.body:
 if el.tag==qn('w:p'):
  p=Paragraph(el,source)
  if p.text.strip():blocks.append(('p',p.style.name,p.text.strip()))
 elif el.tag==qn('w:tbl'):
  t=Table(el,source);blocks.append(('t','',[[c.text for c in r.cells] for r in t.rows]))
ev=json.loads((ROOT/'results/77fe202ea07f/evaluation.json').read_text());rn=json.loads((ROOT/'results/resnet50/evaluation.json').read_text());audit=json.loads((ROOT/'results/full_audit.json').read_text())
BLUE=HexColor('#294C68');GRAY=HexColor('#7F8D99');LIGHT=HexColor('#DAE2E8');BLACK=HexColor('#17212A')
figures=[]
def chart(name,draw):
 pdf=WORK/(name+'.pdf');c=canvas.Canvas(str(pdf),pagesize=(700,350));c.setFillColorRGB(1,1,1);c.rect(0,0,700,350,fill=1,stroke=0);draw(c);c.save()
 page=pdfium.PdfDocument(str(pdf))[0];page.render(scale=3).to_pil().save(WORK/(name+'.png'))
 return WORK/(name+'.png')
def txt(c,x,y,s,size=10,color=BLACK):c.setFillColor(color);c.setFont('Helvetica',size);c.drawString(x,y,str(s))
def bars(name,title,labels,values,maxv=100,unit='Accuracy (%)',target=None):
 def draw(c):
  txt(c,15,326,title,14);left=200;right=655;bottom=48;top=295;row=(top-bottom)/len(labels)
  for tick in range(6):
   x=left+(right-left)*tick/5;c.setStrokeColor(LIGHT);c.line(x,bottom,x,top);txt(c,x-6,31,f'{maxv*tick/5:g}',9)
  txt(c,350,10,unit,10);txt(c,15,304,'Category',9)
  for i,(label,v) in enumerate(zip(labels,values)):
   y=top-(i+1)*row+row*.24;txt(c,15,y+3,label,10);c.setFillColor(BLUE);c.rect(left,y,(right-left)*v/maxv,row*.5,fill=1,stroke=0);txt(c,min(right+4,left+(right-left)*v/maxv+5),y+3,f'{v:,.2f}' if '%' in unit else f'{v:,.0f}',9)
  if target is not None:
   x=left+(right-left)*target/maxv;c.setStrokeColor(BLACK);c.setDash(4,3);c.line(x,bottom,x,top);c.setDash();txt(c,x-30,top+8,f'Target {target:g}%',9)
 return chart(name,draw)
def flow(name,title,labels):
 def draw(c):
  txt(c,15,325,title,14)
  for i,label in enumerate(labels):
   col=i%3;row=i//3;x=20+col*228;y=235-row*122
   c.setStrokeColor(GRAY);c.setFillColor(HexColor('#F2F5F7'));c.roundRect(x,y,205,66,5,fill=1,stroke=1)
   lines=label.split('\n')
   for j,line in enumerate(lines):txt(c,x+12,y+43-j*15,line,11)
   if col<2:
    c.setStrokeColor(BLUE);c.line(x+207,y+33,x+226,y+33);c.line(x+221,y+37,x+226,y+33);c.line(x+221,y+29,x+226,y+33)
   elif i<len(labels)-1:
    c.setStrokeColor(BLUE);c.line(x+103,y-3,x+103,y-20);c.line(x+103,y-20,123,y-20);c.line(123,y-20,123,y-54)
  txt(c,20,35,'Arrows denote processing order; stages are not accuracy forecasts.',9)
 return chart(name,draw)
flow('pipeline','Implemented classification pipeline',['RGB crops\nand manifests','Quality audit\nand geographic grouping','164 colour and\ntexture features','Grouped model\ncomparison','Validation and\nuncertainty threshold','Saved predictor\nand Streamlit interface'])
bars('accounting','Dataset reduction from release to five class cohort',['Audited release','Eligible after audit','After exact deduplication','Five target species'],[23156,14108,13217,9077],25000,'Number of image records')
def hist(c):
 edges=[min(r['width'],r['height']) for r in audit['crops'] if r['width'] and r['height']]; bins=list(range(0,81,8));counts=[sum(a<=x<b for x in edges) for a,b in zip(bins[:-1],bins[1:])];maxv=((max(counts)//1000)+1)*1000
 txt(c,15,326,'Native crop size distribution across the audited release',14)
 for j in range(5):
  y=55+j*240/4;c.setStrokeColor(LIGHT);c.line(65,y,670,y);txt(c,12,y-3,f'{maxv*j/4:,.0f}',9)
 for i,v in enumerate(counts):
  x=67+i*60;c.setFillColor(BLUE);c.rect(x,55,54,240*v/maxv,fill=1,stroke=0);txt(c,x+9,40,f'{bins[i]}-{bins[i+1]-1}',9)
 txt(c,270,14,'Native short edge (pixels)',10);txt(c,12,307,'Images (count)',10)
chart('histogram',hist)
species=['Neem','Coconut','Karanj','Khejri','Babul'];classes=ev['class_order']
def distribution(c):
 txt(c,15,326,'Species composition in the three geographic partitions',14);parts=['train','validation','test'];cs=[BLUE,GRAY,HexColor('#B9C6D0')]
 for j,part in enumerate(parts):c.setFillColor(cs[j]);c.rect(440+j*80,301,9,9,fill=1,stroke=0);txt(c,452+j*80,301,part.title(),9)
 for tick in range(6):y=55+tick*44;c.setStrokeColor(LIGHT);c.line(55,y,675,y);txt(c,22,y-3,str(tick*12),9)
 for i,label in enumerate(classes):
  for j,part in enumerate(parts):
   v=100*ev['class_counts'][part][label]/sum(ev['class_counts'][part].values());c.setFillColor(cs[j]);c.rect(70+i*120+j*26,55,23,220*v/60,fill=1,stroke=0)
  txt(c,75+i*120,38,species[i],10)
 txt(c,260,12,'Species',10);txt(c,15,305,'Share of partition (%)',10)
chart('distribution',distribution)
bars('models','Top one accuracy on the historical geographic test',['Majority baseline','Earlier 124 features','Extra Trees 164 features','Limited ResNet 50'],[100*ev['baseline_test']['accuracy'],48.312119535,100*ev['test']['accuracy'],100*rn['test']['accuracy']],target=85)
bars('recall','Extra Trees recall for each target species',species,[100*ev['per_species'][k]['recall'] for k in classes],unit='Species recall (%)')
def confusion(c):
 txt(c,15,327,'Extra Trees confusion matrix on 1807 historical test images',14);size=47;x0=210;y0=65
 for i,row in enumerate(ev['confusion_matrix']):
  txt(c,95,y0+(4-i)*size+17,species[i],10)
  for j,v in enumerate(row):
   frac=v/sum(row);c.setFillColor(Color(1-.82*frac,1-.68*frac,1-.55*frac));x=x0+j*size;y=y0+(4-i)*size;c.rect(x,y,size,size,fill=1,stroke=0);txt(c,x+15,y+18,v,10,HexColor('#FFFFFF') if frac>.65 else BLACK)
 for j,s in enumerate(species):txt(c,x0+j*size+2,48,s,9)
 txt(c,245,23,'Predicted species',10);txt(c,15,307,'Reference species',10);txt(c,470,200,'Cell labels are counts.',10);txt(c,470,180,'Shading is normalised',10);txt(c,470,165,'within each reference row.',10)
chart('confusion',confusion)
bars('development','Mean development accuracy of selected interventions',['Uncorrected baseline','Channel correction','Colour plus consistency','Mixed ensemble','80 percent centre crop','Rotation augmentation'],[41.0418,41.3433,41.3683,41.4525,40.7606,40.4483],50,'Mean grouped development accuracy (%)')
bars('validation','Accuracy on the repeatedly inspected validation partition',['Uncorrected baseline','Class weighting','Channel correction','Colour plus consistency','Mixed ensemble','Neem Babul specialist'],[28.5714,26.7684,29.8197,29.9584,29.1262,29.5423],50,'Validation accuracy (%)')
bars('gap','Required reduction in historical test errors',['Current errors','Maximum errors at 85%'],[765,271],1000,'Number of misclassified images')
flow('research','Proposed research sequence',['Reviewed species labels\nand better crown imagery','Fixed geographic\ndevelopment partitions','Handcrafted and\npretrained representations','Cross family model\nand ensemble comparisons','Frozen predictor and\nindependent evaluation','Class level analysis\nand reported limitations'])

doc=Document();s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.left_margin=s.right_margin=Inches(.85);s.top_margin=Inches(.75);s.bottom_margin=Inches(.7);s.different_first_page_header_footer=True
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption','List Bullet']:
 st=doc.styles[name];st.font.name='Times New Roman';st.font.size=Pt(11);st.font.color.rgb=RGBColor(0,0,0);st.paragraph_format.line_spacing=1.12;st.paragraph_format.space_after=Pt(7)
for name,size in [('Title',25),('Heading 1',17),('Heading 2',12)]:doc.styles[name].font.size=Pt(size);doc.styles[name].font.bold=True
doc.styles['Heading 1'].paragraph_format.space_after=Pt(12)
doc.styles['Heading 2'].paragraph_format.space_before=Pt(10)
doc.styles['Caption'].font.size=Pt(9);doc.styles['Caption'].font.italic=True
for st in doc.styles:
 for v in list(st.element.iter(qn('w:pBdr'))):v.getparent().remove(v)
doc.core_properties.title='Indian Aerial Tree Species Classification';doc.core_properties.author='Vedant Shende; Prince Raj; Sarthak Maykal'
f=s.footer.paragraphs[0];f.alignment=WD_ALIGN_PARAGRAPH.CENTER
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');f._p.append(field)
def p(t,style=None):
 q=doc.add_paragraph(t,style)
 if style is None:q.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
 return q
pending_break=False
original_heading=doc.add_heading
def heading(text,level=1):
 global pending_break
 q=original_heading(text,level)
 if pending_break:q.paragraph_format.page_break_before=True;pending_break=False
 return q
doc.add_heading=heading
def newpage():
 global pending_break
 pending_break=True
def h(t):doc.add_heading(t,2)
def fig(name,title,source,height=None):
 q=p('');q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.paragraph_format.keep_with_next=True;q.add_run().add_picture(str(WORK/(name+'.png')),width=Inches(5.5 if name=='gap' else 5.7 if name in ['recall','confusion'] else 6.2))
 n=len(figures)+1;caption=f'Figure {n}  {title}';p(caption+'\nSource: '+source,'Caption');figures.append(caption)
def tab(rows):
 t=doc.add_table(rows=0,cols=len(rows[0]));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
 widths=([.48,.58,2.9,2.84] if rows[0][0]=='ID' else [6.8/len(rows[0])]*len(rows[0]))
 for column,width in zip(t.columns,widths):column.width=Inches(width)
 for ri,row in enumerate(rows):
  cells=t.add_row().cells
  for i,v in enumerate(row):
   cells[i].text=v;cells[i].width=Inches(widths[i]);cells[i].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   pr=cells[i]._tc.get_or_add_tcPr();sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E8EDF1' if ri==0 else 'FFFFFF');pr.append(sh)
   for q in cells[i].paragraphs:
    q.paragraph_format.space_after=Pt(.5 if rows[0][0]=='ID' else 4);q.paragraph_format.space_before=Pt(.5 if rows[0][0]=='ID' else 4);q.paragraph_format.line_spacing=1.0
    for r in q.runs:r.font.size=Pt(9);r.bold=ri==0
  tr=t.rows[-1]._tr.get_or_add_trPr();tr.append(OxmlElement('w:cantSplit'))
  if ri==0:tr.append(OxmlElement('w:tblHeader'))
 borders=OxmlElement('w:tblBorders')
 for edge in ['top','left','bottom','right','insideH','insideV']:
  el=OxmlElement('w:'+edge)
  for k,v in [('val','single'),('sz','4'),('color','D9D9D9')]:el.set(qn('w:'+k),v)
  borders.append(el)
 t._tbl.tblPr.append(borders)
 if rows[0][0]!='ID':p('')

# Cover, contents and figure index are dedicated front matter pages.
p('PROJECT REPORT').alignment=WD_ALIGN_PARAGRAPH.CENTER
q=p('Indian Aerial Tree Species Classification','Title');q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.paragraph_format.space_before=Pt(85)
q=p('Experimental Evaluation and Accuracy Improvement Methodology','Subtitle');q.alignment=WD_ALIGN_PARAGRAPH.CENTER
q=p('Submitted by');q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.paragraph_format.space_before=Pt(80)
for name,roll in [('Vedant Shende','BTECH/10662/24'),('Prince Raj','BTECH/10733/24'),('Sarthak Maykal','BTECH/10874/24')]:
 q=p(name+'\n'+roll);q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.paragraph_format.space_after=Pt(20)
q=p('30 November 2026');q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.paragraph_format.space_before=Pt(40)
newpage();doc.add_heading('Contents',1);toc_anchor=p('');newpage();doc.add_heading('List of Figures',1);fig_anchor=p('');newpage()

headmap={1:'Introduction and Scope',2:'System Architecture',3:'Dataset Audit',4:'Geographic Evaluation and Distribution Shift',5:'Model Performance',6:'Experimental Results',7:'Successful Outcomes',8:'Data and Representation Limitations',9:'Modelling and Evaluation Limitations',10:'Analysis of the Accuracy Target',11:'Proposed Data Improvement Methodology',12:'Proposed Preprocessing and Feature Methodology',13:'Proposed Model Comparison',15:'Ensembles and Additional Modalities',17:'Proposed Experimental Programme'}
headings=[];section=0;inabstract=True
doc.add_heading('Abstract',1);headings.append('Abstract')
replace={
 'The exclusion categories above':'The audit excluded 9,048 records: 4,028 with missing legacy metadata, 2,985 with conflicting labels on identical image bytes, 1,953 with legacy-label conflicts, 70 with legacy-status conflicts and 12 undersized crops. These are audit reasons rather than independently verified botanical errors. In particular, missing metadata does not establish that a publication label is incorrect.',
 'An 85% training score':'Training accuracy, top-three accuracy, selective-subset performance and related-image random splits do not establish the full-cohort geographic objective. Changes in sensor, species or eligibility rules require a separately defined benchmark.',
 'Develop a reproducible':'The study aims to develop a reproducible classifier with explicit uncertainty handling and a local demonstration interface.',
 'Achieve at least 85%':'A further objective is at least 85% top-1 agreement with independently reviewed labels on an untouched geographic test, with meaningful recognition of every target species.',
 'Explain errors using':'Error analysis considers image quality, species, geographic location, label provenance and training coverage through reproducible experimental comparisons.',
 'First establish a field-reviewed':'The proposed research direction prioritises a field-reviewed, geographically diverse dataset and an independent geographic test. This addresses uncertainty in reference labels and the limited detail available in many current crown crops.',
 'Keep the required 164-feature':'The 164-feature classifier remains the reference baseline. Compact pretrained CNNs, visual embeddings, extended ResNet fine-tuning and small pretrained transformers form a separate comparative research track.',
 'Use ensembles and additional':'Ensemble and multimodal extensions are conditional on demonstrable complementary signal. Their assessment includes full-cohort accuracy, class recall, macro-F1, coverage and geographic stability.',
 'This report explains':'This study examines the implemented classifier, the experimental evidence, the principal sources of error and the proposed methodology for improving recognition across species and geographic locations.',
 'Evidence labels used here:':'Measured results are distinguished from explanatory hypotheses and proposed experiments throughout the study. The current performance reflects agreement with publication reference labels rather than independently established botanical identification for every tree.',
 'Retain the baseline and small':'The baseline and mild colour correction provide useful reference configurations. Subsequent comparisons require identical cohorts and geographic folds; small observed differences remain inconclusive without analysis of variation across folds and random seeds.',
 'ViT training was reported':'No completed ViT result is included in the measured comparison. Transformer architectures are therefore considered only within the proposed methodology.',
 'The next phase must isolate':'A reviewed diagnostic subset and controlled ablations are required to distinguish the contributions of label quality, image resolution, geographic shift and optimisation.',
 'The precise current reference':'The measured reference accuracy is 57.66%. On the historical cohort of 1,807 images, at least 85% accuracy would require 1,536 correct predictions, compared with the current 1,042. This corresponds to 494 additional correct classifications and a reduction in errors from 765 to at most 271, or 64.6%.',
 'If every currently incorrect Karanj':'If all currently incorrect Khejri and Karanj images were classified correctly while the remaining predictions stayed unchanged, accuracy would reach 63.03%. Minority-class recovery alone is therefore insufficient for the 85% objective. The 515 cross-confusions between Neem and Babul constitute the largest observed concentration of errors.',
 'Primary objective:':'The primary research objective is at least 85% top-1 accuracy over all eligible images in a new geographic test, including images assigned an uncertain prediction status.',
 'Companion criteria to agree':'Proposed companion criteria are macro-F1 and balanced accuracy of at least 0.80 and recall of at least 0.70 for each species. These values are prospective assessment criteria, rather than established results or the current software release policy.',
 'Report per-site and per-species':'Assessment includes per-site and per-species support, uncertainty intervals, image-quality strata, model size and end-to-end inference latency.',
 'For selective prediction, report':'Selective prediction requires joint reporting of accepted accuracy and coverage. Accuracy of 85% on a restricted accepted subset is distinct from the primary full-cohort objective.',
 'The next objective is to find out':'The feasibility of the target depends on the information content of the imagery and the reliability of the labels. A reviewed high-quality pilot provides a basis for assessing whether additional modelling, improved sensing or a revised task definition is justified.',
 'Begin with 50 to 100':'The proposed diagnostic cohort comprises an initial review batch of 50 to 100 candidate trees per species across several sites. Sampling is stratified by species, location, native image size, label source and uncertainty, with both typical and difficult examples. Particular attention is given to Neem–Babul confusion and underrepresented Khejri and Karanj conditions.',
 'For each tree retain':'Each reviewed record would retain publication and alternative labels, the canonical taxon, reviewer and evidence reference, acquisition date, native resolution, crown geometry, physical-tree identity and source-scene identity. Identity uncertainty and species uncertainty would be recorded separately, with independent review and adjudication for disputed cases.',
 'Ask the dataset publisher':'Publisher consultation could clarify label provenance, conflicting duplicate images, source-scene identities and the availability of original-resolution crowns.',
 'Review missing-metadata':'Recovery of excluded records would follow a documented evidence policy, with analysis of the resulting species and geographic coverage and a versioned cohort definition.',
 'Normalise taxonomy':'A reviewed synonym map would support taxonomic consistency while retaining original names and distinctions between biologically different taxa.',
 'Use approximate-image':'Approximate-image similarity and scene metadata would complement exact hashes in identifying repeated trees and near-duplicate crops.',
 'The preferred source is an Indian':'A suitable acquisition source would pair verified Indian tree identities with original overhead imagery. Potential collaborations include forestry surveys, municipal inventories, agricultural institutions and university collections. Eligibility depends on complete crowns, reliable identity links, relevant dates and sensors, and appropriate reuse rights.',
 'If original-resolution data cannot':'Where original crown images are unavailable, a controlled survey could pair overhead imagery with independently reviewed ground evidence for the same tree. UAV and SkySat observations would be analysed as distinct sensor domains before any pooled evaluation.',
 'A planning range of 500':'A provisional acquisition range of 500 to 1,000 distinct training trees per species could guide sampling across locations. This is a planning assumption rather than an accuracy guarantee. Class-by-site learning curves would determine subsequent acquisition priorities, with new test locations reserved before model development.',
 'Recover larger original crown':'The preprocessing study would quantify native spatial resolution, crown diameter in pixels, blur, clipping, shadow, saturation and background fraction. Quality distributions would be compared within species and locations. The extractor minimum of 3 by 3 pixels establishes computational validity, not adequate biological detail.',
 'Evaluate predeclared native':'Predeclared native-size bands would support comparison of recognition quality and retained coverage; candidate bands include below 8, 8–15, 16–31 and at least 32 pixels, subject to sample support.',
 'Review crown centring':'The crop study would compare original crowns, reviewed masks and modest contextual margins. The existing 25-pair mask experiment is insufficient to establish a general segmentation benefit.',
 'Test aspect-ratio':'Resize and padding policies would be evaluated using the input requirements of each pretrained model. Enlarging a tensor does not increase the native detail available in a crown.',
 'Use mild rotation':'Training augmentation would include conservative rotation, reflection and colour perturbations. The unsuccessful classical rotation experiment remains a reference rather than evidence against all augmentation strategies.',
 'Track A preserves':'The fixed-feature track retains exactly 164 features while evaluating revised labels, higher-quality crowns and mild colour correction. Any altered feature definition would require a new schema and verified consistency between training and inference.',
 'Track B relaxes':'The expanded-representation track considers circular hue summaries, multiscale texture, reliable crown-shape descriptors and pretrained embeddings. Learned feature selection and dimensionality reduction would be fitted within training folds, with results reported separately from the 164-feature baseline.',
 'Plot development errors':'Error analysis would examine species, location, native size, quality and label source. Feature-block importance, embedding neighbourhoods and background-only controls could test whether recognition depends on species information or scene-related confounding. Label-derived fields, coordinates, filenames and identifiers are excluded from recognition predictors.',
 'Use a staged shortlist':'The proposed model study uses a staged shortlist. Architecture availability does not establish performance on the present dataset, and the untested candidates are distinguished from the completed experiments in Section 6.',
 'First screen frozen':'Initial screening would compare frozen embeddings and compact CNNs on fixed development groups. Only the strongest candidates would proceed to broader tuning and repeated seeds. Additional capacity would be justified by learning curves and error analysis rather than architecture size alone.',
 'Compare out-of-fold errors':'Ensemble feasibility would be assessed through group-disjoint out-of-fold predictions from handcrafted features, compact CNNs and pretrained embeddings. Disagreement and correlated errors indicate whether the systems contain complementary information. Oracle selection remains an analytical upper bound rather than a deployable result.',
 'If errors are complementary':'Where complementary errors are observed, simple probability averaging provides the first ensemble baseline. Blend weights and regularised stacking would be estimated from grouped out-of-fold predictions, with class alignment, calibration, latency and memory assessed alongside recognition quality.',
 'A Neem–Babul expert remains':'A renewed Neem–Babul specialist would be justified only by stronger representations or improved reference examples, since the same-feature specialist did not improve validation. Evaluation would include gating errors and the effect on the complete five-class classifier.',
 'The release includes Sentinel':'The release includes linked Sentinel-1, Sentinel-2 and PlanetScope time-series views that are not inputs to the current RGB classifier. A multimodal study would first establish band availability, missingness, dates, cloud quality and spatial support before selecting temporal summaries or fusion methods.',
 'Where appropriate reflectance':'Where suitable reflectance bands exist, seasonal trajectories may offer complementary information. Coarse pixels can contain multiple crowns and background vegetation. RGB-only, temporal-only and fused systems would therefore be compared on the same eligible cohort, with shared-pixel and shared-scene grouping and explicit reporting of missing-modality exclusions.',
 'A field application combining':'Paired overhead and ground photographs, a local UAV study, hierarchical labels or a human-assisted shortlist represent alternative task definitions. Their results would require separate benchmarks and would not establish the original five-species SkySat objective.',
 'Self-supervised domain adaptation':'Self-supervised adaptation on additional training imagery is a later research option. The independent evaluation domain would remain outside adaptation, with source rights and input compatibility documented.',
 'P0 tasks establish':'The proposed programme is organised by research dependency. P0 denotes data validity and reproducibility, P1 denotes primary recognition experiments, and P2 denotes conditional extensions. The entries describe planned investigations rather than measured accuracy improvements.'
}
def clean(t):
 t=re.sub(r'\s*\[(?:L|R)\d+[^\]]*\]','',t)
 for start,new in replace.items():
  if t.startswith(start):return new
 t=t.replace('must remain separate','are treated as separate sources').replace('must not be presented as a successful class result','does not establish successful recognition of the class')
 t=t.replace('Define and record the selection rule before the next cycle.','The next experimental cycle therefore requires an explicitly defined selection rule.')
 t=t.replace('Record code and cache provenance explicitly before larger experiments.','More complete code and cache provenance would strengthen reproducibility.').replace('Update the status from an experiment registry and introduce a versioned source snapshot.','An experiment registry and versioned source snapshot would improve traceability.')
 t=t.replace('rather than naming hardware as the single cause of the plateau','through controlled comparisons')
 t=t.replace('and controlled ablations, through controlled comparisons','and controlled ablations')
 t=t.replace('These results show effort and narrow the next choices.','These comparisons establish the empirical basis for subsequent methodological choices.')
 t=t.replace('Audit of and model available spectral time series','Audit and modelling of available spectral time series')
 t=t.replace('Use pretraining and controlled fine-tuning;','Pretraining and controlled fine-tuning are proposed;').replace('Do not train a large ViT from scratch.','Training a large ViT from scratch is outside the proposed scope.')
 t=t.replace('Cache embeddings once; choose scale and head on development groups.','Embedding caches and development-only selection would support reproducible comparisons.')
 t=t.replace('Use reviewed data and learning curves.','Reviewed data and learning curves would support this comparison.')
 t=t.replace('Extension of and extend ResNet-50 fine-tuning','Extended ResNet-50 fine-tuning').replace('Packaging of model and verify the demonstration','Model packaging and demonstration validation')
 return t

for kind,style,text in blocks:
 if kind=='p' and (style=='Title' or text=='30 November 2026'):continue
 if kind=='p' and ('laptop' in text.lower() or text.startswith('Review verification:')):
  if text.startswith('ViT training'):p(clean(text))
  continue
 if kind=='p' and style=='Heading 1':
  num=int(re.match(r'\d+',text).group())
  if num==6 and section==6:
   newpage();doc.add_heading('Experimental Results Continued',2);continue
  section=num;inabstract=False;newpage();title=f'{list(headmap).index(num)+1} {headmap[num]}';doc.add_heading(title,1);headings.append(title)
  if num==2:fig('pipeline','Implemented system architecture','Project source modules and application.');continue
  if num==3:fig('accounting','Sample accounting across filtering stages','Full audit and saved 164-feature evaluation.');continue
  if num==4:fig('distribution','Species proportions across the geographic partitions','Saved train, validation and test class counts.');continue
  if num==5:fig('models','Comparison on the historical geographic test','Saved Extra Trees, earlier baseline and ResNet evaluations; n = 1,807.');continue
  if num==10:fig('gap','Error reduction required to reach the accuracy objective','Derived from the saved confusion matrix; the target is hypothetical.');continue
  continue
 if kind=='t':
  if text[0][0]=='System or target':tab(text[:5]);continue
  if text[0][0] in ['Part','Component','Audit or filtering stage','Species','Native short edge','System or target']:continue
  if text[0][0]=='ID':
   text=copy.deepcopy(text);text[0]=['ID','Priority','Proposed investigation','Assessment criterion']
   for row in text[1:]:row[2]=re.sub(r'^(Resolve|Review|Audit|Measure|Acquire|Reserve|Create|Reproduce|Compare|Repeat|Fit|Evaluate|Repair|Test|Run|Revisit|Use|Calibrate|Score|Package) ',lambda m:{'Resolve':'Resolution of ','Review':'Review of ','Audit':'Audit of ','Measure':'Measurement of ','Acquire':'Acquisition of ','Reserve':'Reservation of ','Create':'Development of ','Reproduce':'Reproduction of ','Compare':'Comparison of ','Repeat':'Replication of ','Fit':'Fitting of ','Evaluate':'Evaluation of ','Repair':'Extension of ','Test':'Investigation of ','Run':'Analysis of ','Revisit':'Reassessment of ','Use':'Application of ','Calibrate':'Calibration of ','Score':'Evaluation of ','Package':'Packaging of '}[m.group(1)],row[2])
   if text[1][0]=='E19':newpage();doc.add_heading('Proposed Experimental Programme Continued',2)
  for row in text:
   for i,v in enumerate(row):row[i]=clean(v)
  tab(text);continue
 if style=='Heading 2':
  if section==10 and text=='Research decision':continue
  if text=='Conservative data handling':continue
  if inabstract and text=='Executive summary':continue
  rename={'Recommended direction':'Research direction','How to use these results':'Interpretation of the experiments','ResNet and ViT status':'Neural network results','First build a reviewed diagnostic cohort':'Diagnostic cohort design','Recover useful data carefully':'Review of excluded records','Acquire the right new observations':'Acquisition criteria','Scale only after the pilot works':'Sampling and learning curves','Improve information before enlarging tensors':'Image quality characterisation','Define an honest target':'Prospective assessment criteria','What does not establish 85 percent':'Interpretation of the accuracy objective','Research decision':'Feasibility assessment','Build ensembles from complementary evidence':'Ensemble complementarity','Use specialists only when the signal changes':'Specialist model hypothesis','What remains uncertain':'Unresolved sources of error'}
  h(rename.get(text,text));continue
 if section==10 and text.startswith('The next objective is to find out'):continue
 t=clean(text)
 if t:p(t) # Narrative prose replaces task-style bullet instructions.
 # Insert explanatory figures next to the relevant discussion.
 if section==3 and t.startswith('The full audit records'):
  newpage();doc.add_heading('Native Image Resolution',2);fig('histogram','Histogram of audited native crop sizes','Full audit; 23,156 decoded images, eight-pixel bins. The last bin includes 72–79 pixels.')
 if section==5 and t.startswith('Karanj precision'):
  newpage();doc.add_heading('Species Recognition and Error Structure',2);fig('recall','Per-species recall of the Extra Trees classifier','Saved 164-feature classification report.');fig('confusion','Count and row-normalised error structure','Saved 164-feature confusion matrix. Darker cells indicate larger within-row shares.')
 if section==6 and t.startswith('The present evidence favours'):
  newpage();doc.add_heading('Quantitative Comparison of Interventions',2);fig('development','Selected grouped development results','Saved experiment JSON files; mean of the three fixed development folds.');fig('validation','Selected validation comparisons','Saved experiment files; n = 1,442. Validation has been inspected repeatedly.')

newpage();doc.add_heading('Conclusion',1);headings.append('Conclusion')
fig('research','Proposed sequence for subsequent research','Proposed methodology; no accuracy gain is implied.')
p('The project establishes a reproducible crown-classification prototype and documents extensive experimentation. The measured 57.66% top-1 accuracy is accompanied by weak recognition of several species and substantial geographic variation. The principal research priorities are independently reviewed labels, improved crown information and controlled comparisons of pretrained representations. Ensembles and additional modalities remain conditional on complementary evidence. The 85% objective remains unverified and requires a new independent geographic evaluation.')
h('Study limitations');p('The main cohort is evaluated against publication labels. The historical validation and test partitions have already informed project analysis, and the limited ResNet experiment does not represent exhaustive neural optimisation. Reported software tests address selected implementation behaviours rather than botanical validity. Proposed sample sizes, model families and acceptance thresholds are methodological assumptions, not evidence of future performance.')
newpage();doc.add_heading('References',1);headings.append('References')
for t in [
 'Planet. Agroforestry tree species identification India dataset. https://source.coop/planet/agroforestry-tree-species-identification-india. Dataset attribution: Planet; CC BY-NC 4.0.',
 'Project experimental records. results/77fe202ea07f/evaluation.json and splits.json; results/fe2196406cec/evaluation.json; results/resnet50/evaluation.json. These records provide the historical performance and partition counts.',
 'Project data audit. results/full_audit.json. Native dimensions, exclusions, image hashes and publication-label inventory.',
 'Project intervention records. results/imbalance_164.json; color_normalization_164.json; orientation_164.json; geographic_ensemble_164.json; label_consistency_164.json; validation_improvements_164.json; neem_babul_specialist_164.json; fresh_label_development_164.json; crop_experiment_164/metrics.json.',
 'Project acquisition and annotation records. results/annotation_review/results.json and mask_trial.json; results/wetveg_karanj/audit.json and comparison.json; results/field_match/audit.json; data/field_references/audit.json.',
 'PyTorch. Transfer Learning for Computer Vision Tutorial. https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html. Torchvision model catalogue: https://docs.pytorch.org/vision/stable/models.html.',
 'Oquab, M., et al. DINOv2 Learning Robust Visual Features without Supervision. 2023, revised 2024. https://arxiv.org/abs/2304.07193.',
 'Touvron, H., et al. Training data efficient image transformers and distillation through attention. 2020, revised 2021. https://arxiv.org/abs/2012.12877.',
 'Cong, Y., et al. SatMAE official implementation. https://github.com/sustainlab-group/SatMAE.',
 'scikit-learn. Cross-validation and probability calibration documentation. https://scikit-learn.org/stable/modules/cross_validation.html and https://scikit-learn.org/stable/modules/calibration.html.'
]:p(t).alignment=WD_ALIGN_PARAGRAPH.LEFT
p('Local paths are relative to /home/vedant/Projects/tree-classification. Figures are derived from saved experimental records; no new training experiment is reported in this revision.','Caption')

page_map=json.loads((WORK/'page_map.json').read_text()) if (WORK/'page_map.json').exists() else {}
def index_entries(anchor,entries):
 for text in entries:
  el=OxmlElement('w:p');anchor._p.addprevious(el);q=Paragraph(el,anchor._parent);q.paragraph_format.tab_stops.add_tab_stop(Inches(6.7),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS);q.paragraph_format.space_after=Pt(9);q.add_run(text+'\t'+str(page_map.get(text,'00')))
index_entries(toc_anchor,headings);index_entries(fig_anchor,figures)
for q in doc.paragraphs:
 for border in list(q._p.iter(qn('w:pBdr'))):border.getparent().remove(border)
doc.save(TARGET);(WORK/'index.json').write_text(json.dumps({'headings':headings,'figures':figures},indent=2));print(TARGET);print('Figures',len(figures))
