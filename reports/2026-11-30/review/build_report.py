from pathlib import Path
import json
from math import ceil
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path('/home/vedant/Projects/tree-classification')
OUT = ROOT / 'reports/2026-11-30'
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin, sec.bottom_margin = Inches(.7), Inches(.65)
sec.left_margin = sec.right_margin = Inches(.75)
sec.footer_distance = Inches(.28)
for name in ['Normal', 'Title', 'Subtitle', 'Heading 1', 'Heading 2', 'Heading 3', 'List Bullet', 'List Number']:
    s=doc.styles[name]
    s.font.name='Liberation Sans'
    s.font.color.rgb=RGBColor(0,0,0)
    s.font.size=Pt(10.5)
    s.paragraph_format.space_after=Pt(7)
    s.paragraph_format.line_spacing=1.08
doc.styles['Title'].font.size=Pt(25)
doc.styles['Title'].font.bold=True
doc.styles['Subtitle'].font.size=Pt(12)
for name,size in [('Heading 1',17),('Heading 2',12),('Heading 3',11)]:
    doc.styles[name].font.size=Pt(size)
    doc.styles[name].font.bold=True
    doc.styles[name].paragraph_format.space_before=Pt(10)
    doc.styles[name].paragraph_format.space_after=Pt(6)
doc.core_properties.title='Indian aerial tree species classification project report'
doc.core_properties.subject='Project analysis and a research plan toward 85 percent accuracy'
doc.core_properties.author='Tree Classification Project'
f=sec.footer.paragraphs[0]
f.alignment=WD_ALIGN_PARAGRAPH.RIGHT
r=f.add_run('Tree classification project  |  ');r.font.size=Pt(8)
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');f._p.append(fld)
pages=[]
def p(t,style=None): return doc.add_paragraph(t,style)
def h(t): return doc.add_heading(t,2)
def b(t): return p(t,'List Bullet')
def page(t):
    if pages: doc.add_page_break()
    pages.append(t)
    doc.add_heading(t,1)
def table(headers,rows,widths):
    dense = headers[0] == 'ID'
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for c,w in zip(t.columns,widths): c.width=Inches(w)
    for i,v in enumerate(headers):t.rows[0].cells[i].text=str(v)
    for row in rows:
        cells=t.add_row().cells
        for i,v in enumerate(row):cells[i].text=str(v)
    pr=t._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for edge in ['top','left','bottom','right','insideH','insideV']:
        el=OxmlElement('w:'+edge)
        for key,val in [('val','single'),('sz','4'),('color','D9D9D9')]:el.set(qn('w:'+key),val)
        borders.append(el)
    pr.append(borders)
    for ri,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr()
        if ri==0:trpr.append(OxmlElement('w:tblHeader'))
        trpr.append(OxmlElement('w:cantSplit'))
        for ci,cell in enumerate(row.cells):
            cell.width=Inches(widths[ci]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr=cell._tc.get_or_add_tcPr()
            shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E8EDF1' if ri==0 else ('F6F7F8' if ri%2==0 else 'FFFFFF'));tcpr.append(shade)
            margins=OxmlElement('w:tcMar')
            for edge in ['top','bottom','left','right']:
                v=OxmlElement('w:'+edge);v.set(qn('w:w'),'55' if dense and edge in ['top','bottom'] else '85');v.set(qn('w:type'),'dxa');margins.append(v)
            tcpr.append(margins)
            for para in cell.paragraphs:
                para.paragraph_format.space_after=Pt(.5 if dense else 2);para.paragraph_format.space_before=Pt(.5 if dense else 2);para.paragraph_format.line_spacing=1.03
                for run in para.runs:run.font.size=Pt(9);run.font.bold=ri==0
    p('')
    return t

ev=json.loads((ROOT/'results/77fe202ea07f/evaluation.json').read_text())
rn=json.loads((ROOT/'results/resnet50/evaluation.json').read_text())
names={'azadirachta indica':'Neem','cocos nucifera':'Coconut','pongamia pinnata':'Karanj','prosopis cineraria':'Khejri','vachellia nilotica':'Babul'}

pages.append('Executive summary')
p('Indian aerial tree species classification project report','Title')
p('Project assessment and a research plan toward 85 percent accuracy','Subtitle')
p('30 November 2026  |  Academic project review')
h('Executive summary')
p('We have built a working research prototype that classifies a single overhead RGB tree crown into five Indian tree species. The project includes dataset acquisition and auditing, a shared 164-feature extractor, geographic evaluation, classical model comparisons, a limited ResNet-50 study, and a Streamlit demonstration. The current limitation is recognition quality across species and locations, rather than the absence of a working pipeline.')
p('The strongest saved dashboard model is Extra Trees, with 57.66% top-1 accuracy on 1,807 historical test images. It is not a Random Forest result. A majority-class guess already achieves 54.51%, while the model has only 30.83% balanced accuracy and 0.318 macro-F1. Khejri recall is zero and Karanj recall is 2.63%. The target of 85% has not been achieved. [L1]')
p('The central diagnosis is a combination of limited native image detail, unresolved label provenance, uneven species and geographic coverage, and representations that do not separate similar crowns reliably. The limited ResNet experiment reached 44.11% on the same historical test. It does not settle the potential of a properly trained neural model. [L2, L3]')
h('Recommended direction')
b('First establish a field-reviewed, geographically diverse dataset and reserve a genuinely new test set. Better training labels and better-resolved crowns have higher priority than simply adding more model names.')
b('Keep the required 164-feature system as a reproducible baseline. In a separately labelled research track, compare compact pretrained CNNs, stronger visual embeddings, fuller ResNet training, and small pretrained transformers.')
b('Use ensembles and additional sensor or seasonal data only after demonstrating independent signal. Measure full-cohort accuracy, class recall, macro-F1, coverage, and geographic stability together.')
b('Use December for staged, reviewable experiments and a documented professor update. Treat 85%+ as a research objective conditional on data and evaluation results, not a promised outcome of receiving a new laptop.')
p('Review verification: all four existing project tests passed in 20.80 seconds. The active 164-feature bundle loads successfully, has the expected feature count, and matches the checksum in its evaluation report. Historical training was not rerun for this assessment.')

page('1 Report outline and project scope')
p('This report explains the current system, distinguishes successful engineering from weak model performance, analyses the experiments already attempted, and sets out a prioritised recovery programme. It is intended to support a technical discussion with the supervising professor and guide the next implementation cycle.')
table(['Part','Sections and purpose'],[
('System and evidence','2 to 6  Architecture, audited data, evaluation design, measured results, and completed experiments'),
('Lessons','7 to 9  What went right, what went wrong, and why the current methods plateaued'),
('Recovery programme','10 to 16  Target definition, data, preprocessing, models, training, ensembles, and trustworthy evaluation'),
('Execution','17 to 20  Experiment backlog, December schedule, resources, risks, deliverables, and decisions'),
('Evidence appendix','21 and 22  Local evidence index and primary technical references')],[1.6,5.4])
h('Problem statement')
p('Given one overhead RGB image crop containing one tree crown, predict Neem, Babul, Coconut, Khejri, or Karanj. Evaluation should estimate performance on different geographic groups from those used for training. The present labels are curated publication labels; independent botanical verification is not established for the main cohort.')
h('Objectives')
b('Develop a reproducible classifier with honest uncertainty handling and an accessible local demonstration.')
b('Achieve at least 85% top-1 agreement with independently reviewed reference labels on an untouched geographic test, while maintaining meaningful performance for every target species.')
b('Explain errors using image quality, species, location, source provenance, and training coverage; maintain an experiment ledger that supports reproducible comparisons.')
h('Boundaries')
p('This is crown-level classification. Automatic tree detection, counting, height estimation, whole-scene mapping, leaf identification, and general botanical identification are separate tasks. A switch to leaf photographs, fewer species, one city, or only larger crowns would create a different benchmark and must be described explicitly.')
p('Evidence labels used here: measured means recorded in saved outputs or verified during this review; interpretation means a plausible explanation; proposed means an experiment or development task still to perform. The user reports a hardware-limited ViT attempt and an incoming new laptop, but no completed ViT evaluation is present in the inspected project.')

page('2 Current architecture and implementation')
p('The implemented system follows a sensible sequence: raw RGB crops and manifests, quality and label audit, geographic grouping, feature extraction and caching, grouped model selection, validation of an uncertainty threshold, model packaging, and a shared prediction function used by Streamlit. [L3, L4]')
table(['Component','Implemented behaviour'],[
('Data audit','Joins publication and AOI manifests to legacy metadata; decodes images; records dimensions and SHA-256; flags exclusions and conflicting exact duplicates.'),
('Geographic split','Groups by region, identities, close coordinates, and overlapping crop footprints; assigns disjoint training, validation, test, and development folds.'),
('Image representation','57 RGB plus 57 HSV colour features, 40 GLCM texture features, and 10 LBP features. Exactly 164 features for the current final baseline.'),
('Model selection','Random Forest search and comparisons with Extra Trees and histogram gradient boosting; later scripts compare SVM, XGBoost, weighting, and mixtures.'),
('Prediction','Loads a project-created bundle; checks feature schema, feature order, and package versions; returns ranked candidates and an uncertainty status.'),
('Dashboard','Overview, live examples, bounded batch upload, model results, audit counts, supported species, native image dimensions, and prediction CSV export.'),
('Deep learning','Separate ResNet-50 feature cache and evaluation; checkpoint saved separately. Current upload inference still uses the handcrafted model.')],[1.45,5.55])
h('Engineering value')
p('The same feature implementation serves training and inference, reducing preprocessing drift. Input validation rejects incompatible, corrupt, very small, oversized, and ambiguous image inputs. Model files and evaluation outputs are traceable through hashes. Dashboard scores are labelled as model scores rather than calibrated probabilities.')
h('Current state')
p('The active dashboard prefers models/predictor_164.joblib. Its verified version is 77fe202ea07f, estimator ExtraTreesClassifier, threshold 1.01, and validated flag false. A threshold above one intentionally marks all current predictions Uncertain. The ResNet checkpoint is not wired into this upload predictor. [L1, L4]')
p('The report therefore separates a functioning software prototype from an accepted recognition system. The former exists; the latter remains an open research objective.')

page('3 Dataset audit and usable sample accounting')
p('All 23,156 expected release RGB images were present in the saved full audit. Completeness of download is a success, but it does not establish suitability of every image or correctness of every species label. [L2]')
table(['Audit or filtering stage','Records'],[
('Expected and audited images','23,156'),('Missing legacy metadata','4,028'),('Identical image bytes with conflicting labels','2,985'),('Conflicting legacy labels requiring review','1,953'),('Legacy status requiring review','70'),('Crops below the computational minimum','12'),('Eligible before exact deduplication','14,108'),('Eligible duplicate copies removed','891'),('Unique images outside five target classes','4,140'),('Final five-class experiment','9,077')],[5.2,1.8])
p('The exclusion categories above are final audit reasons and sum to 9,048 records. They are not five independently verified kinds of biological mislabelling. In particular, missing metadata is not proof of a wrong publication label, and disagreement between label versions requires provenance review. [L1, L2]')
h('Native image detail')
p('The full audit records 15,782 images with a short edge below 16 pixels, or about 68.2% of the release; the observed short-edge range is 1 to 73 pixels. This statistic describes the full audited release, not just the five-class training cohort. Tiny crops provide limited crown texture and shape evidence. Resizing them enlarges the existing information rather than recovering leaves or branches.')
h('Label provenance')
p('Publication labels, legacy labels, label status, prediction fields, and annotation links must remain separate. The current baseline excludes unresolved conflicts conservatively. That protects the experiment, but it can also remove substantial useful data and change class and geographic coverage. A reviewed policy may recover valid records; automatic wholesale inclusion would be unjustified.')
p('Ground photographs and public occurrence points can help a reviewer establish identity. They become overhead training examples only when the same physical tree is linked to an appropriate crown image with adequate positional and temporal evidence. More coordinates alone are not more labelled crowns.')

page('4 Geographic evaluation and distribution shift')
p('The five-class cohort contains 5,828 training images, 1,442 validation images, and 1,807 test images. There are 26 training, seven validation, and nine test geographic groups. The implementation keeps entire regions together and merges them further when identity, proximity within 50 metres, or overlapping crop footprints require it. [L1, L5]')
table(['Species','Train','Validation','Test'],[(names[c],ev['class_counts']['train'][c],ev['class_counts']['validation'][c],ev['class_counts']['test'][c]) for c in ev['class_order']],[2.8,1.4,1.4,1.4])
p('Species proportions shift substantially. Karanj is only 241 of 5,828 training images, about 4.1%, but 303 of 1,442 validation images, about 21.0%. Neem is about 39.5% of training and 54.5% of test. This helps explain why a test headline can look stronger than validation while representing poor balanced recognition; it does not establish a single cause of the gap.')
table(['Native short edge','Train','Validation','Test'],[
('Below 8 pixels','1,061','507','199'),('8 to 15 pixels','2,169','578','539'),('At least 16 pixels','2,598','357','1,069')],[2.8,1.4,1.4,1.4])
h('Consequences for interpretation')
p('Validation has about 75.2% of images below 16 pixels; test has about 40.8%. Different species mixtures, image sizes, and sites therefore coexist. The lower validation accuracy cannot be attributed entirely to label noise or entirely to resolution without controlled analysis.')
p('Pali contributes 762 test images, about 42.2% of the test cohort, and achieves 74.15% accuracy. Removing it diagnostically leaves 45.65% accuracy on the other 1,045 images. This is a descriptive sensitivity calculation, not a replacement benchmark. Jaisalmer has only two test examples, so its 100% score is not convincing evidence of regional generalisation.')
p('Geographic separation is a strength, but the available group count limits uncertainty estimation. Parent scene identifiers, near duplicates, acquisition dates, and broader spatial dependence still deserve explicit auditing; a 50-metre buffer alone does not prove complete independence.')

page('5 Measured baseline and ResNet performance')
table(['System or target','Top 1','Balanced accuracy','Macro F1'],[
('Majority-class test baseline',f"{ev['baseline_test']['accuracy']:.2%}",'20.00%','0.141'),
('Earlier 124-feature model','48.31%','31.65%','0.307'),
('Current 164-feature Extra Trees',f"{ev['test']['accuracy']:.2%}",f"{ev['test']['balanced_accuracy']:.2%}",f"{ev['test']['macro_f1']:.3f}"),
('Limited ResNet-50',f"{rn['test']['accuracy']:.2%}",f"{rn['test']['balanced_accuracy']:.2%}",f"{rn['test']['macro_f1']:.3f}"),
('Project objective','At least 85%','Review with class recall','Must improve materially')],[2.95,1.1,1.6,1.35])
p('All test figures above use the historical cohort. The Extra Trees model gets 1,042 of 1,807 images correct, only 57 more correct than always predicting Neem. Its top-3 accuracy is 94.63%, which supports presenting a shortlist for review but is not 94.63% species identification accuracy. Three guesses among five classes is a much easier task. [L1, L6]')
table(['Species','Correct and total','Recall','F1'],[(names[c],f"{ev['confusion_matrix'][i][i]} / {int(ev['per_species'][c]['support'])}",f"{ev['per_species'][c]['recall']:.2%}",f"{ev['per_species'][c]['f1-score']:.3f}") for i,c in enumerate(ev['class_order'])],[2,2,1.5,1.5])
p('Karanj precision is recorded as 100%, but it comes from one correct Karanj prediction and must not be presented as a successful class result. Recall and support reveal the actual failure.')
h('The most consequential confusions')
p('The confusion matrix contains 341 Babul images predicted as Neem and 174 Neem images predicted as Babul. These 515 cross-confusions account for 67.3% of all 765 test errors. Of 60 Khejri images, 53 are predicted as Neem. Thus the model frequently collapses similar crowns into the dominant class.')
h('Uncertainty and runtime')
p('No validation threshold met the release criteria. Accepted coverage is zero on known validation and test images, and all predictions are Uncertain. Zero unknown acceptance is therefore not evidence of useful unknown-species detection. Saved warm inference p95 is 35.7 ms over 30 decoded images for the current baseline; this excludes decoding, uploads, and dashboard rendering. [L1]')

page('6 Completed experiments and their lessons')
p('The project has already explored multiple families and interventions. These results show effort and narrow the next choices. Development means the mean across frozen training-group folds; validation refers to the separate but repeatedly inspected 1,442-image partition. These quantities must not be mixed with the historical test score.')
table(['Experiment','Measured result','Lesson'],[
('164-feature model search','27 tuning trials plus the default full-feature baseline across RF, Extra Trees and histogram boosting; selected development accuracy 41.04%.','Estimator choice helped the historical test, but grouped development remains weak. [L1]'),
('Class weighting and scaled RBF SVM','10 candidates; best accuracy 41.04%; best macro-F1 0.279 versus 0.252.','Weighting redistributes errors; it did not create an accuracy breakthrough. [L7]'),
('Separate validation with class weights','Accuracy 28.57% to 26.77%; macro-F1 0.181 to 0.223.','Better minority balance can lower aggregate accuracy. [L8]'),
('Exposure and channel correction','Best development 41.34%; validation 29.82% versus 28.57%.','Small useful signal, not a solution to missing detail. [L8, L9]'),
('Rotation averaging and augmentation','Development 40.91% and 40.45% versus 41.04%.','The tested rotations did not improve top-1 accuracy. [L10]'),
('Central crop changes','80% crop 40.76%; 65% crop 39.48% versus 41.04%.','Blind cropping can remove useful crown pixels. [L11]'),
('Seven base models and four mixtures','Mixed ensemble 41.45% development and 29.13% validation.','Similar representations gave little complementary gain. [L12]')],[1.6,2.7,2.7])
h('How to use these results')
p('Retain the baseline and small colour correction as reference candidates. Do not repeatedly run the same unproductive search because more compute becomes available. A new experiment should change a plausible bottleneck and be compared on identical rows and folds. Tiny differences need fold-level and seed-level checks before adoption.')
p('The present evidence favours improving the signal and labels before substantially enlarging the classical hyperparameter search. It does not prove an absolute accuracy ceiling for the dataset.')

page('6 Completed experiments continued')
table(['Experiment','Measured result','Lesson'],[
('Label consistency weights','Colour plus consistency: 41.37% development; 29.96% validation, 432 correct versus 430 with colour alone.','Only two additional validation successes; model disagreement is a review hint, not botanical proof. [L13]'),
('Neem and Babul specialists','Six specialist variants; best development-selected expert gives 29.54% validation versus 29.82% colour baseline.','The same 164 features do not reliably resolve the difficult pair. [L14]'),
('Additional publisher records','423 unique group-aligned candidates; development 40.89% to 40.90%.','More examples with similar evidence did not materially change accuracy. [L15]'),
('Publisher annotation agreement','4,443 training links agree; 1,385 ambiguous or missing; double weighting reaches 40.86% versus 41.04%.','Agreement within publisher evidence is not independent field verification. No linked disagreements were found in this subset. [L16]'),
('Recovered crown masks','25 usable pairs; augmented development 40.99% versus 41.04%.','Too few matches and no gain in this setup; segmentation remains unproven at useful scale. [L17]'),
('WetVeg external augmentation','179 target polygons, 177 edge-clipped; zero retained at tested target scales.','No new training samples entered this comparison; this is an acquisition mismatch, not a negative result for all external data. [L18]'),
('GBIF and Mula reference searches','3,671 screened observations with zero overlaps; 1,742 Mula target observations with no compatible checked aerial coverage.','Point records and media cannot replace verified tree-to-crown pairs. [L19, L20]')],[1.6,2.7,2.7])
h('ResNet and ViT status')
p('Three ResNet-50 configurations were compared using ImageNet V2 weights. The selected frozen-feature linear probe achieved 33.29% mean development, 28.50% validation, and 44.11% historical test accuracy. Two classifier regularisation settings and a two-epoch final-bottleneck fine-tuning variant were tested. [L6]')
p('ViT training was reported by the student as infeasible on the current laptop. The inspected source and saved results do not contain a completed ViT experiment, checkpoint, or measured accuracy. It belongs in the proposed comparison programme, not the completed-results table.')

page('7 What went right')
h('A working end to end baseline')
p('The project progressed from a dataset and plan to an executable classifier and demonstration. The 164-feature vector has explicit names, ordering, numerical checks, and shared training and inference code. Feature-block comparisons and the earlier 124-feature model provide reference points rather than relying on one unexplained result.')
h('Conservative data handling')
p('The audit accounted for the full RGB release, checked manifests and metadata, decoded images, recorded native dimensions, identified identical-image conflicts, and removed duplicate copies. This exposed a much smaller defensible five-class cohort than the raw release count suggested. Filtering is imperfect, but identifying uncertainty is better evidence than treating every published row as equally reliable.')
h('Meaningful evaluation design')
p('The code separates geographic groups, duplicate identities, nearby crops, and overlapping footprints before scoring. Class support checks reduce the risk of empty-class folds. The majority baseline, class-level metrics, per-region results, and image-size breakdowns reveal weaknesses that overall accuracy would conceal. [L1, L5]')
h('Substantial experimental coverage')
p('Model families, colour and texture blocks, crop fractions, rotations, balancing, site weights, specialist models, consistency weights, annotation links, masks, and a neural baseline have all been examined. Several apparently promising ideas were rejected after comparison. These negative findings save future effort when their scope is stated carefully.')
h('Responsible presentation of uncertainty')
p('The dashboard identifies the model as experimental, shows native pixel dimensions, labels scores honestly, and preserves the Uncertain outcome when validation finds no workable cutoff. Demo examples come from a labelled manifest and are explicitly described as already evaluated samples. The software does not substitute filenames or expected labels for predictions.')
h('Reproducibility and verification')
p('Saved splits, prediction files, model cards, package versions, cache identities, checksums, and a feature contract support replay. During this review the current model loaded with the expected 164 inputs, matched the recorded checksum, and retained its failed-release flag. Four existing tests passed, covering feature parity, geographic grouping, a synthetic training and UI flow, and invalid upload handling.')
p('These tests establish selected software behaviours on fixtures. They do not validate botanical labels, prove 85% accuracy, or constitute a new device or browser acceptance run.')

page('8 What went wrong in data and representation')
h('Too little observable biological detail')
p('A substantial part of the release consists of very small crowns. Histograms and texture descriptors can reflect illumination, background soil, shadows, and JPEG artefacts as much as species. This is a plausible explanation for weak separation, supported by poor scores on many small-image subsets, but it is not a measured information-theoretic ceiling. A classifier cannot reliably use anatomical details absent from the pixels.')
h('Unresolved ground truth and selection effects')
p('Publication and legacy records disagree, identical images occur under different labels, and many records lack legacy metadata. Conservative exclusions reduce ambiguity but also alter the available population. We have not independently established which source is correct in each conflict. Neither high model confidence nor a low consistency score is sufficient to relabel a tree. Replacing one uncertain label with a model guess risks circular evaluation.')
h('Uneven species and geographic coverage')
p('Karanj has 241 training images compared with 2,300 Neem images. Khejri has 857 training images yet zero test recall, showing that sample count alone is not the answer. Geographic, seasonal, quality, and label-source diversity may be inadequate even when total class counts look reasonable. The difficult test classes also have only 38 and 60 examples, limiting stable per-class inference.')
h('The hand-designed representation loses spatial structure')
p('Colour histograms discard the arrangement of crown pixels. GLCM and LBP retain local texture but are fragile when very few valid neighbours exist. Hue statistics also merit scrutiny because hue wraps and becomes unstable at low saturation. The 164-feature contract is implemented correctly for its definitions; correct computation does not guarantee discriminative biology.')
h('External data did not become compatible training data')
p('WetVeg supplied mostly partial polygons and no crops satisfying the chosen scale-matched extractor rules. This does not rule out a separately designed high-resolution pretraining use, but the saved augmentation added zero samples. GBIF and Mula searches lacked compatible overhead coverage and individual-tree confirmation. Broad public-data searches therefore consumed work without resolving the missing training pairs.')
h('What remains uncertain')
p('We cannot currently apportion the total error between label quality, image resolution, site shift, representation, and optimisation. The next phase must isolate these causes through a reviewed diagnostic subset and controlled ablations, rather than naming hardware as the single cause of the plateau.')

page('9 What went wrong in modelling and research process')
h('Accuracy first selection favours the dominant class')
p('The current train.py ranks final candidates by development accuracy, with macro-F1 as a tie-breaker. The roadmap described macro-F1-led selection, so the implemented objective and planning text are not fully aligned. The selected Extra Trees model has no class weighting. This is not inherently incorrect, but it fits the observed tradeoff: higher aggregate accuracy alongside near-zero recognition of two classes. Define and record the selection rule before the next cycle. [L1, L3]')
h('The neural comparison was deliberately restricted')
p('ResNet uses 96 by 96 padded inputs and caches features from a mostly frozen network. The fine-tuned variant updates the final bottleneck and linear head for two epochs, with batch-normalisation statistics frozen. There is no GPU device path, training augmentation, validation-based early stopping, or broad schedule comparison in that script. The selected result is a frozen-feature probe, not a fully trained five-species ResNet. More training could help, but might also overfit weak labels. [L6]')
h('Shared errors limit ensembles')
p('Combining several models built on the same colour and texture vector changes decision boundaries but cannot add missing crown structure. The observed mixed-ensemble improvement is small. A specialist using the same features also failed to improve validation. Model diversity must be demonstrated through different correct and incorrect predictions, not inferred from different algorithm names.')
h('The historical holdouts are no longer fresh')
p('Validation has been consulted across multiple experiments and the historical test has already been inspected in several reports. Geographic disjointness still matters, but repeated analysis makes these data part of the research history. The 57.66% and 44.11% comparisons are retrospective; a new final claim needs a new locked evaluation. [L1, L6, L12, L13]')
h('Operational and documentation gaps')
p('Several experiments hard-code the reference run and feature cache filename. This makes dataset replacement and replay less flexible. Optional geospatial dependencies and the separate CPU-only torch environment need a complete setup specification. Model identity does not capture every training-script change, and cached feature reuse does not independently rehash every underlying image at load time. Record code and cache provenance explicitly before larger experiments.')
p('The roadmap and live progress file retain older download or started-run states, although later outputs show completed work. No Git repository was detected at the inspected project root. These are traceability and maintenance gaps, not proof of incorrect current predictions. Update the status from an experiment registry and introduce a versioned source snapshot.')

page('10 What moving from 55 to 85 percent requires')
p('The precise current reference is 57.66%, often rounded conversationally to about 55%. On a cohort of 1,807 images, reaching at least 85% requires 1,536 correct predictions. The current result has 1,042 correct, so the same-cohort arithmetic would require 494 additional correct predictions and reduce errors from 765 to at most 271. This is a 64.6% reduction in current errors, not a small tuning adjustment.')
h('Where improvement must come from')
p('If every currently incorrect Khejri and Karanj image became correct while all other decisions stayed unchanged, accuracy would rise only to 63.03%. Minority-class recovery is necessary for a useful system, but the target also requires substantially better recognition of Neem, Babul, and Coconut. The 515 Neem–Babul cross-confusions are the largest measured opportunity. These calculations prioritise work; they are not achievable-gain forecasts.')
h('Define an honest target')
b('Primary objective: at least 85% top-1 accuracy across every eligible image in a newly locked geographic test, including predictions flagged Uncertain.')
b('Companion criteria to agree before training: suggested macro-F1 at least 0.80, balanced accuracy at least 0.80, and recall at least 0.70 for every target species. These are proposed research acceptance criteria, not the current implemented release rules.')
b('Report per-site and per-species support, uncertainty intervals, quality strata, model size, end-to-end latency, and the exact evaluated model artifact.')
b('For selective prediction, report accepted accuracy and coverage together. Achieving 85% on a very small accepted subset is a separate result and does not meet the primary objective.')
h('What does not establish 85 percent')
p('An 85% training score, a random split containing related crowns, a new majority-heavy test distribution, a top-3 score, successful demo images, or the removal of difficult samples after seeing their errors would not establish the intended result. A different input sensor, class list, or quality policy needs its own explicitly scoped benchmark.')
h('Research decision')
p('The next objective is to find out whether accurate species identification is feasible with the available image and label quality. Treat 65%, 75%, and 85% as review milestones if useful, not as predicted stages. If a reviewed high-quality pilot remains weak, change the sensing or task design before buying further compute or running many larger models.')

page('11 Data repair and acquisition plan')
h('First build a reviewed diagnostic cohort')
p('Begin with 50 to 100 candidate trees per species across several sites as a practical review batch, not a statistically sufficient final benchmark. Sample by species, location, image size, source, and uncertainty. Include typical easy cases as well as difficult errors so review does not become a collection of only ambiguous trees. Prioritise Neem–Babul confusion, Khejri coverage, and clean Karanj examples.')
p('For each tree retain the raw publication label, alternatives, canonical scientific name, review outcome, reviewer, evidence reference, acquisition date, native resolution, crown polygon, tree identity, scene identity, and geographic group. Mark identity and species uncertainty separately. Two independent reviews plus adjudication are preferable for disputed records when botanical expertise is available.')
h('Recover useful data carefully')
b('Ask the dataset publisher to explain current and legacy label sources, conflicting duplicate images, source-scene identities, and whether larger original crowns are available.')
b('Review missing-metadata and conflicting-label exclusions by class and region. Recover records only under a documented evidence policy, then version the revised cohort and its split assignments.')
b('Normalise taxonomy through a reviewed synonym map while preserving original names. Do not merge biologically different taxa to make classification easier.')
b('Use approximate-image similarity and scene metadata to identify near duplicates and repeated trees that exact byte hashes miss.')
h('Acquire the right new observations')
p('The preferred source is an Indian field survey that supplies verified tree identities and original overhead imagery together. Seek university, forestry, municipal, agricultural, arboretum, and publisher collaborations. Public occurrence portals remain discovery aids. Check exact species, complete crowns, dates, sensor, spatial precision, reuse rights, and evaluation overlap before downloading at scale.')
p('If original-resolution data cannot be recovered, plan a controlled crown-imagery collection with reviewed tree IDs. Record ground evidence and overhead views of the same individuals. A new UAV dataset must be evaluated as a new sensor domain; mixing it with SkySat does not automatically improve satellite performance.')
h('Scale only after the pilot works')
p('A planning range of 500 to 1,000 genuinely distinct training trees per class across multiple locations can guide acquisition, but no universal sample count guarantees 85%. Use class-by-site learning curves to decide the next batch. Reserve new test locations before training, and never convert test errors into training labels for the same evaluation cycle.')

page('12 Image quality preprocessing and features')
h('Improve information before enlarging tensors')
p('Recover larger original crown images when possible; quantify ground sampling distance, crown diameter in pixels, blur, clipping, shadow, saturation, and background fraction. Compare image quality within species and sites to avoid confusing quality with class composition. A minimum 3 by 3 crop is a numerical extractor requirement, not a scientifically adequate crown image.')
h('Quality and crop experiments')
b('Evaluate predeclared native short-edge bands, such as below 8, 8 to 15, 16 to 31, and at least 32 pixels, if enough examples exist. Report both quality-filtered performance and retained coverage.')
b('Review crown centring and segmentation on development data. Compare original crops, reviewed masks, and modest contextual margins. A mask can remove background cues but can also remove valid crown pixels; the 25-pair trial is not conclusive.')
b('Test aspect-ratio-preserving resize and padding against a declared alternative at resolutions supported by each pretrained model. Avoid assuming a 224-pixel tensor contains 224 pixels of native crown detail.')
b('Use mild rotation, flips, brightness and colour perturbations on training images only. Inspect transformations for biological plausibility. Keep the failed classical rotation result as a reference, rather than assuming neural augmentation must also fail.')
h('Two representation tracks')
p('Track A preserves exactly 164 features for the existing project contract: rerun on corrected labels and better crowns, compare mild colour correction, and retain RF, Extra Trees and boosting baselines. Any change to histogram or texture definitions requires a new schema and train-inference parity checks.')
p('Track B relaxes the feature contract explicitly: compare circular hue summaries, multiscale texture, crown-shape descriptors, and pretrained visual embeddings. Shape features require reliable masks and scale; do not manufacture missing geometry. Use feature selection or PCA only within training folds. Report the expanded representation separately from the fixed 164-feature baseline.')
h('Diagnostics that explain the plateau')
p('Plot development errors by species, site, native size, quality, and label source. Use feature-block permutation importance on held-out development groups and inspect embedding neighbours. Train simple background-only and resolution-only controls to test whether apparent species signal is actually scene or image-quality information. Do not use coordinates, IDs, filenames, publication predictions, or species-derived vectors as recognition inputs.')
p('Super-resolution is a low-priority ablation. Generated texture is not recovered botanical evidence; any downstream improvement must survive a locked independent evaluation.')

page('13 Model comparison programme')
p('Use a staged shortlist rather than training every available network. All entries below are proposed comparisons unless already listed in Section 6. The model catalogue establishes available architecture families, not their accuracy on this project. [R1]')
table(['Priority and family','Proposed comparison','Reason and condition'],[
('First  Compact CNNs','ResNet-18 or 34, EfficientNet-B0, MobileNetV3','Relatively modest transfer-learning baselines; compare with the same folds and sensible native-detail controls.'),
('First  Repair ResNet-50','Frozen probe versus gradual unfreezing of later stages and then the full backbone','Separate representation limitations from the two-epoch final-bottleneck restriction. Use reviewed data and learning curves.'),
('First  Frozen visual embeddings','Pretrained DINOv2 embeddings with regularised logistic regression or SVM','Tests a different feature source without first funding extensive fine-tuning. Cache embeddings once; choose scale and head on development groups. [R3]'),
('Second  Modern CNN','ConvNeXt Tiny or EfficientNet-V2 small','Test a different inductive bias if earlier CNNs show transferable signal; assess training and inference cost.'),
('Second  Small transformer','Pretrained DeiT Tiny or Small, small ViT, or Swin Tiny','Use pretraining and controlled fine-tuning; patch sizes and native crop detail are critical. Do not train a large ViT from scratch. [R4]'),
('Second  Tabular alternatives','Regularised logistic regression, SVM, CatBoost or LightGBM on valid features or embeddings','Bounded comparison; RF, Extra Trees and XGBoost already explored. New algorithm names alone are low-value.'),
('Later  Remote sensing encoders','Compatible pretrained satellite encoder such as SatMAE','Use only if sensor, channels, spatial scale and required preprocessing fit the data; temporal or multispectral models need those inputs. [R5]')],[1.5,2.65,2.85])
h('Selection principle')
p('First screen frozen embeddings and compact CNNs on fixed development groups. Advance at most two or three promising systems to fuller tuning and multiple seeds. Add larger networks only if the smaller models show learnable signal and the error analysis identifies useful capacity. Pretraining on general images or remote sensing is a candidate advantage, not proof of Indian species recognition.')

page('14 Training recipe and laptop strategy')
h('Fix the experiment interface first')
p('Create a common configuration for dataset version, label policy, class order, split version, input transforms, architecture, pretrained weights, seed, loss, optimiser, schedule, batch size, and device. Save epoch histories, best checkpoint, elapsed time, peak memory, and all out-of-fold predictions. This makes the RF and neural comparisons auditable.')
h('Proposed neural training sequence')
b('Start with a small reviewed subset and confirm the network can fit a tiny clean training batch. Failure here suggests a label, class-order, preprocessing, or optimisation problem before it suggests insufficient model size.')
b('Establish a frozen pretrained-feature probe. Then train the classifier head, unfreeze later stages with a lower backbone learning rate, and compare full fine-tuning only where compute and data support it. This follows the distinction between feature extraction and fine-tuning. [R2]')
b('Use an initial planning budget around 20 to 50 maximum epochs with early stopping, rather than assuming two epochs or a fixed long run is sufficient. Stop using a geographically separate inner validation set; do not use the final test for checkpoint selection.')
b('Tune a small learning-rate and weight-decay range. Inspect both training and validation curves, class recall and loss; compare a scheduler and warm-up only where the curves justify them. Record effective batch size and all seeds.')
b('Compare ordinary cross-entropy with one balancing intervention at a time: class-weighted loss, balanced batches, or a controlled focal-loss variant. Focal loss is an optional adaptation from detection, not a guaranteed classifier improvement. Excess emphasis on hard noisy examples may hurt. [R6]')
b('Test mild label smoothing and MixUp or CutMix only after a reliable baseline. Strong mixing can erase already tiny discriminative crown evidence; keep original-label and unaugmented controls.')
h('Hardware reality')
p('The existing torch requirements use CPU-only wheels and the ResNet script does not select a GPU. A new laptop will not accelerate this script through its GPU automatically. Verify the actual processor, RAM, GPU, VRAM, operating system, compatible PyTorch build, device detection, and a small forward-backward benchmark before setting batch sizes.')
p('Use cached frozen embeddings on CPU while awaiting hardware. On a compatible accelerator, start with a small batch and measure memory; use supported mixed precision and gradient accumulation when needed. These are resource controls, not sources of new image information. [R7] If the laptop lacks suitable acceleration, university GPU access is a contingency subject to availability; no access or training-time promise is assumed.')

page('15 Ensembles additional modalities and new scope')
h('Build ensembles from complementary evidence')
p('Compare out-of-fold errors from the best handcrafted model, strongest compact CNN, and strongest frozen embedding model. Measure disagreement, pairwise error correlation, and the proportion of cases at least one model gets right. An oracle that chooses the correct member is only an upper-bound diagnostic, never a deployable accuracy result.')
p('If errors are complementary, start with simple probability averaging after checking class alignment and calibration. Learn blend weights or a regularised stacker only from group-disjoint out-of-fold predictions. A meta-model must not see in-sample predictions from the base models or any final-test labels. Compare the ensemble with the single best member and include its latency and memory costs.')
h('Use specialists only when the signal changes')
p('A Neem–Babul expert remains a reasonable research question because that pair dominates errors. The existing same-feature specialist failed. A renewed specialist should use better reviewed paired examples or a stronger representation, with a learned or fixed development-only gate. Audit gate mistakes as well as expert accuracy, and retain the five-class system as the comparison.')
h('Multiple dates and spectral information')
p('The release includes Sentinel-1, Sentinel-2 and PlanetScope time-series views linked through manifests. These have not been integrated into the current RGB classifier. Inspect real schemas, available bands, missingness, acquisition dates, cloud quality and spatial support before choosing seasonal vegetation summaries, temporal models, or multimodal fusion. [L21]')
p('Where appropriate reflectance bands exist, seasonal red, near-infrared or vegetation-index trajectories could provide additional evidence. Coarser pixels can contain several crowns, soil or crops; they must not be described as pure tree spectra. Prevent neighbouring trees sharing pixels or source scenes from entering different splits. Compare RGB-only, temporal-only and fused systems on the same eligible cohort, and report any missing-modality exclusions.')
h('Other possible task changes')
p('A field application combining an overhead crown with ground leaf or bark photographs could be valuable, but it changes the input requirements and needs a paired dataset. A local high-resolution UAV study, fewer species, hierarchical species groups, or a human-assisted shortlist also changes the success definition. Present these as alternative scopes for professor agreement, not routes to claim the original five-species SkySat target.')
p('Self-supervised domain adaptation on additional overhead training imagery is a later option. Keep the locked test domain outside that adaptation for the intended inductive evaluation, and confirm source rights and pretrained-model terms before reuse.')

page('16 Evaluation protocol that can support 85 percent')
h('Freeze a new evaluation contract')
p('Write down classes, taxonomy, sensors, quality rules, label-review policy, target population and all metrics before looking at new test predictions. Retain the historical data for comparative research but identify it as previously inspected. Assign newly acquired locations to a protected final test before model development.')
h('Keep related examples together')
p('Use physical tree, site, parent image, acquisition sequence, shared coarse sensor pixel, exact duplicate and near-duplicate identities when grouping. Review spatial buffers against crown size and scene overlap rather than treating the current 50 metres as universally adequate. Grouped cross-validation is the appropriate starting principle for related observations. [R8]')
h('Separate learning selection calibration and testing')
b('Fit learned scaling, imputation, feature selection, PCA, weighting estimates, label-consistency models, and neural weights only on training portions of each fold.')
b('Use inner geographic validation for hyperparameters and early stopping, or a clearly separated development partition. Use separate grouped calibration data or explicit grouped cross-fitting for probability calibration and threshold selection.')
b('Choose an explicit multi-objective selection rule before running candidates. For example, maximise macro-F1 subject to acceptable balanced accuracy and class recall, then inspect the accuracy tradeoff. Keep the primary 85% full-cohort objective visible.')
b('Freeze one complete predictor and its thresholds before scoring the new final test. Save predictions for every eligible test tree, including rejected or uncertain cases; do not refit and attach the old score to a changed artifact.')
h('Make the result statistically interpretable')
p('Report accuracy, balanced accuracy, macro-F1, per-class precision and recall, confusion matrices, and class/site sample counts. Bootstrap by independent site or scene where enough groups exist, rather than pretending every nearby tree is independent. Report the uncertainty and limitations of small group counts.')
p('As a planning heuristic, reserve roughly 100 to 200 reviewed test trees per species over multiple genuinely independent sites if acquisition permits. This is not a power calculation or a guarantee; determine the final design from site availability and desired interval precision. A point estimate above 85% and a lower confidence bound above 85% are different evidential standards.')
h('Calibrate and test abstention separately')
p('Evaluate reliability, multiclass log loss, Brier-style error, accepted accuracy, coverage, unsupported-input acceptance and quality rejection. Calibration aims to improve the interpretation of confidence; it does not supply missing species evidence or guarantee higher top-1 accuracy. [R9] Keep difficult but eligible test images in the primary denominator.')

page('17 Prioritised experiment register')
p('P0 tasks establish trustworthy data and comparisons. P1 tasks test high-value recognition changes. P2 tasks are conditional extensions. Each experiment needs a hypothesis, a versioned cohort, a single main change, fixed grouped folds, saved predictions, and a decision. No accuracy uplift below is assumed in advance.')
table(['ID','Priority','Experiment or task','Decision evidence'],[
('E01','P0','Resolve publication and legacy label provenance with the publisher','Documented source policy and evidence for recoverable records'),
('E02','P0','Review a species-by-site diagnostic batch with botanical support','Confirmed identities, review agreement, unresolved cases retained'),
('E03','P0','Audit near duplicates, parent scenes and repeated trees','No forbidden train-to-holdout identity or scene overlap'),
('E04','P0','Measure quality by species and location','Size, blur, clipping, shadow and label-source distributions'),
('E05','P0','Acquire original higher-resolution crown views','Verified same-tree links and native-detail improvement'),
('E06','P0','Reserve new geographic test sites','Locked IDs and review labels, untouched during development'),
('E07','P0','Create versioned data and experiment configurations','Replayable run without hard-coded cache assumptions'),
('E08','P0','Reproduce baseline on the revised data','Same rows, folds, metrics and artifact identity recorded'),
('E09','P1','Compare native-size thresholds and quality gates','Accuracy and recall alongside retained coverage'),
('E10','P1','Compare masks and contextual crop margins','Enough reviewed crowns; improvement across groups'),
('E11','P1','Repeat colour correction on reviewed data','Stable gain larger than seed and fold variation'),
('E12','P1','Fit corrected 164-feature RF and Extra Trees','Class-level comparison with historical behaviour'),
('E13','P1','Evaluate compact CNN transfer learning','Out-of-fold gains over fixed-feature baseline'),
('E14','P1','Repair and extend ResNet-50 fine-tuning','Learning curves, checkpoint selection and class recall'),
('E15','P1','Evaluate frozen DINOv2 embeddings and simple heads','Signal gain without extensive end-to-end training'),
('E16','P1','Compare loss balancing with balanced sampling','Macro-F1, accuracy and minority recall tradeoff'),
('E17','P1','Test augmentation strength and resize policy','Useful signal preserved; no validation transformation leakage'),
('E18','P1','Repeat promising models with several seeds','Variation small enough to support the selection')],[.6,.65,3.1,2.65])
p('Suggested first model budget: screen compact CNN, repaired ResNet, and frozen embeddings; advance only the strongest candidates. A larger search should follow evidence of useful new signal, not precede the data audit.')

page('17 Experiment register continued')
table(['ID','Priority','Experiment or task','Decision evidence'],[
('E19','P1','Run species-by-site learning curves','Identify classes or sites benefiting from more independent trees'),
('E20','P1','Review confusion-focused new acquisitions','Less Neem–Babul confusion without collapsing other classes'),
('E21','P1','Compare small pretrained ViT or DeiT','Measured advantage after memory and input-resolution checks'),
('E22','P1','Compare ConvNeXt Tiny or EfficientNet-V2 small','Gain justifies compute versus compact CNN'),
('E23','P1','Measure ensemble error complementarity','Oracle diagnostic and disagreement reveal useful diversity'),
('E24','P1','Test simple cross-family probability averaging','Out-of-fold gain over the best single member'),
('E25','P2','Fit a regularised out-of-fold stacker','Grouped meta-training; stable gain over averaging'),
('E26','P2','Revisit Neem–Babul expert with new representation','Gate and expert improve whole-system predictions'),
('E27','P2','Test circular hue or multiscale feature definitions','Versioned schema; worthwhile improvement over 164 baseline'),
('E28','P2','Test additional boosting or linear families','Controlled comparison without a large low-value search'),
('E29','P2','Audit and model available spectral time series','Usable bands, dates, spatial support and missingness proven'),
('E30','P2','Test RGB and temporal or spectral fusion','Improves same-cohort results with modality ablations'),
('E31','P2','Test compatible remote sensing pretrained encoder','Correct sensor scale and channel handling established'),
('E32','P2','Test self-supervised adaptation on training imagery','Benefit survives held-out sites; no locked-test adaptation'),
('E33','P2','Use expert-reviewed active learning batches','More confirmed informative trees per review hour'),
('E34','P2','Test conservative pseudo-labelling','Independent reviewed validation improves; no circular labels'),
('E35','P2','Test super-resolution only as an ablation','Downstream gain without treating invented detail as ground truth'),
('E36','P1','Calibrate final candidates and test abstention','Reliability and coverage improve on separate groups'),
('E37','P0','Score the locked test once after freezing','Full-cohort metrics, intervals and immutable predictions'),
('E38','P0','Package model and verify the demonstration','Same saved model, preprocessing, class order and UI result')],[.6,.65,3.1,2.65])
p('Pseudo-labelling is lower priority because the current model fails badly on several species; it could reinforce those errors. Any use must exclude validation and final-test imagery and should follow, rather than replace, independent label acquisition.')

page('18 December execution plan')
p('The schedule below is a proposed work programme for December 2026. It depends on access to suitable imagery, reviewers and compute. The new laptop is expected according to the student; no arrival date or performance specification is assumed.')
table(['Period','Main work','Concrete output and review gate'],[
('1 to 7 December','Freeze historical evidence; resolve data policy; review diagnostic samples; audit site and quality coverage; reserve prospective test sites.','Dataset version and evidence ledger; baseline replay; review of whether the current imagery contains enough usable species signal.'),
('8 to 14 December','Recover larger crowns or acquire paired observations; run compact CNNs, frozen visual embeddings and the repaired ResNet baseline. Verify hardware when available.','Comparable out-of-fold predictions, learning curves and class recall; shortlist at most two or three systems.'),
('15 to 21 December','Tune shortlisted models; targeted data collection; evaluate small transformer if justified; test cross-family averaging and optional modalities.','Measured gains across groups and seeds; failure analysis; freeze the chosen preprocessing and architecture.'),
('22 to 28 December','Use separate calibration; freeze final artifact; evaluate new locked test when adequate independent labels exist; integrate the selected predictor.','Final metrics with uncertainty and coverage; saved predictions and model card; reproducible demonstration.'),
('29 to 31 December','Prepare professor report and presentation; document remaining limitations and next study.','Auditable final update with achieved results, failed approaches and remaining dependencies.')],[1.25,2.75,3])
h('What can proceed before the laptop arrives')
p('Data review, taxonomy, duplicate and scene audits, acquisition requests, baseline replay, experiment configurations, frozen-feature head comparisons, report maintenance and test design can proceed on CPU. Large end-to-end fine-tuning should wait for a measured compute plan rather than block these tasks.')
h('Decision if progress remains weak')
p('If reviewed data still yields poor grouped performance across both compact CNNs and frozen embeddings, pause further architecture expansion. Investigate high-resolution acquisition, date or spectral information, or a clearly agreed narrower application. A rigorous negative finding is preferable to a misleading 85% claim.')
p('If new geographic test data is not ready by the end of December, deliver the implemented system, development findings, reviewed-data progress and the exact test dependency. Do not relabel the historical test as independent simply to meet the calendar.')

page('19 Resources risks and contingencies')
h('Resources to secure')
b('Botanical reviewer or forestry collaborator for disputed species and physical-tree identities; a second reviewer for an adjudication subset where feasible.')
b('Publisher or survey contact for original image resolution, parent scenes, label provenance, and a verified tree-to-crown manifest.')
b('A measured training environment with enough RAM and storage for the chosen crops, caches and checkpoints. Record GPU memory if available rather than specifying a laptop purchase from this report.')
b('A source-control snapshot, compact versioned configurations, dependency locks, durable artifact storage and an experiment ledger.')
table(['Risk','Why it matters','Response'],[
('Weak or unresolvable labels','More powerful models can fit incorrect reference targets.','Review provenance; retain unknown review outcomes; acquire independent references.'),
('Insufficient native detail','Upscaling does not create species anatomy.','Recover original crowns; test a high-quality pilot; change sensing if required.'),
('Geographic confounding','High scores can reflect dominant sites or backgrounds.','Group by scene and tree; diversify acquisition; report per-site metrics.'),
('GPU unavailable or unsuitable','Incoming hardware may still use CPU-only training.','Benchmark the actual device; cache embeddings; use smaller models or available institutional compute.'),
('Many small experiments','Repeated selection can overfit the development process.','Prioritise hypotheses, cap searches, record rejected candidates and use fresh evaluation.'),
('External-source mismatch','New images may have wrong classes, scale or incomplete crowns.','Screen a small sample before large downloads or annotation work.'),
('Scope drift to obtain 85%','Leaf images or fewer classes can create an easier but different task.','Agree scope changes explicitly and report both benchmark definitions.'),
('Licensing or access limits','Not all source or pretrained assets permit the same reuse.','Retain attribution and check the actual terms for each planned acquisition.')],[1.45,2.65,2.9])
p('No defensible accuracy gain, training duration, or total cost can be estimated from the laptop purchase alone. Use a small benchmark to measure images per second, peak memory, epoch time and storage growth. Use a small acquisition pilot to estimate review time and the fraction of candidates that become usable labelled crowns.')

page('20 Deliverables and recommended decisions')
h('What the next project report should contain')
b('Problem statement, supported sensors and species, related technical work, architecture, dataset provenance, taxonomy and review process.')
b('Exact usable sample accounting; class, site and quality distributions; split and leakage audit; the independent-test contract.')
b('Baseline comparisons and ablations with identical evaluation cohorts; neural training curves; all important negative findings and their bounded interpretation.')
b('Confusion matrices, per-class precision and recall, macro-F1, balanced accuracy, full-cohort top-1 accuracy, uncertainty intervals, and selective coverage.')
b('A saved model card, immutable predictions, preprocessing and package versions, code snapshot, resource measurements, limitations and a reproducible demonstration.')
h('Implementation handoff checklist')
b('Replace hard-coded experiment references with a shared configuration and dataset manifest. Preserve the historical outputs unchanged.')
b('Add a GPU-capable device path and complete neural setup when hardware supports it; record the exact weights and preprocessing used.')
b('Add targeted tests when implementing new data joins, reviewed labels, fold isolation, neural checkpoint loading, class-order alignment and model selection. The four existing tests remain a useful starting point, not comprehensive coverage.')
b('Connect the chosen neural or ensemble predictor to the application only after it has its own verified evaluation artifact. Keep latency and output semantics clear for each model family.')
b('Refresh the roadmap and progress summary from the experiment ledger; distinguish planned, started, finished, adopted and rejected work.')
h('Decisions to take with the professor')
p('First, confirm whether the final submission must preserve exactly 164 features, or whether deep learning and multimodal methods can become the main predictor. The report recommends retaining the fixed-feature baseline either way. Second, agree on access to reviewed Indian trees and better crown imagery. Third, approve an independent geographic test and companion class-level acceptance criteria before further tuning.')
h('Project assessment')
p('The implementation is a credible research prototype with substantial experimental effort and candid reporting. Its current accuracy is not yet a useful five-species identification result. The strongest route forward is verified data and improved native evidence, followed by controlled pretrained-model comparisons, selective use of ensembles and additional modalities, and a new locked evaluation. Receiving a better laptop enables experiments; successful data and evaluation work will determine whether 85%+ is attainable.')

page('21 Local evidence index')
p('Paths below are relative to the project root /home/vedant/Projects/tree-classification. They identify the primary saved evidence for this report. Historical experiment metrics were read from these files rather than recomputed by retraining.')
sources=[
('L1','results/77fe202ea07f/evaluation.json and model_card.md','Current 164-feature model, inventory, tuning, metrics, classes, regions and uncertainty policy.'),
('L2','results/full_audit.json','Full inventory, exclusions, dimensions, labels, provenance fields and image hashes.'),
('L3','src/tree_classifier/train.py and features.py','Actual model selection, feature definitions, package contract and artifact generation.'),
('L4','app.py and src/tree_classifier/predict.py','Active model preference, UI behaviour, shared prediction and bundle validation.'),
('L5','src/tree_classifier/splits.py and results/77fe202ea07f/splits.json','Grouping rules, saved split memberships and development fold assignments.'),
('L6','results/resnet50/evaluation.json and src/tree_classifier/resnet50_experiment.py','Completed ResNet comparison, CPU training design, limited fine-tuning and checkpoint.'),
('L7','results/imbalance_164.json','Class weighting and scaled SVM candidates.'),
('L8','results/validation_improvements_164.json','Separate validation comparisons of class weighting and colour correction.'),
('L9','results/color_normalization_164.json','Exposure and channel correction on development folds.'),
('L10','results/orientation_164.json','Rotation averaging and augmentation comparisons.'),
('L11','results/crop_experiment_164/metrics.json','Crop fraction experiments and development size breakdowns.'),
('L12','results/geographic_ensemble_164.json','Base models, probability mixtures and repeated validation results.'),
('L13','results/label_consistency_164.json','Nested label-support weighting and validation comparisons.'),
('L14','results/neem_babul_specialist_164.json','Six specialist variants and selected validation result.')]
for k,path,desc in sources:
    p(k+'  '+path)
    q=p(desc);q.paragraph_format.space_after=Pt(9)

page('21 Local evidence index continued')
for k,path,desc in [
('L15','results/fresh_label_development_164.json','Additional publisher annotations and group-aligned sample experiment.'),
('L16','results/annotation_review/results.json','Publisher annotation agreement status and weighting study.'),
('L17','results/annotation_review/mask_trial.json','25-pair recovered-crown mask trial.'),
('L18','results/wetveg_karanj/audit.json and comparison.json','WetVeg polygon eligibility and zero-added-sample comparison.'),
('L19','results/field_match/audit.json and karanj_targeted.json','GBIF screening and bounded targeted follow-up.'),
('L20','data/field_references/audit.json','Mula reference observations and checked imagery coverage.'),
('L21','data/agroforestry-tree-species-identification-india/dataset_and_labels_context.txt','Available remote-sensing views, metadata joins and missing raw GSV imagery.'),
('L22','results/fe2196406cec/evaluation.json and model_card.md','Earlier 124-feature model and historical benchmark.'),
('L23','tests/test_pipeline.py','Four software tests rerun for this review.'),
('L24','README.md, PROGRESS_UPDATE.md and Tree_Classification_Roadmap.md','Setup, historical progress, target and prior planning; older status statements require reconciliation.')]:
    p(k+'  '+path);p(desc)
h('Verification record from 30 November 2026')
p('Command: .venv/bin/python -m pytest -q. Result: four tests passed in 20.80 seconds. These tests use synthetic fixtures and Streamlit AppTest; they are not a new accuracy experiment.')
p('The bundle at models/predictor_164.joblib loaded through the project predictor. Version 77fe202ea07f, estimator ExtraTreesClassifier, 164 features, threshold 1.01, validated false. Its SHA-256 matched model_sha256 in the corresponding evaluation.json.')
p('Derived calculations in this report use the saved split memberships, crop dimensions, confusion matrix and regional counts. No historical model was retrained, no new botanical labels were asserted, and no existing result or training script was changed as part of this report.')

page('22 Primary technical references')
p('The following primary documentation and research sources support the proposed methods. Their published benchmark results are not estimates of this project’s attainable accuracy. Sources were checked on 30 November 2026.')
refs=[
('R1','Torchvision Models and pretrained weights','https://docs.pytorch.org/vision/stable/models.html','Architecture catalogue and weight-specific input transforms. Used to identify comparison families, not transfer their benchmark scores.'),
('R2','PyTorch Transfer Learning for Computer Vision','https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html','Distinguishes frozen feature extraction from backbone fine-tuning.'),
('R3','Oquab and colleagues DINOv2','https://arxiv.org/abs/2304.07193','Research basis for testing general pretrained visual features. Applicability to these crowns remains experimental.'),
('R4','Touvron and colleagues Data efficient image transformers','https://arxiv.org/abs/2012.12877','DeiT and transformer pretraining or distillation as candidate approaches.'),
('R5','Cong and colleagues SatMAE official repository','https://github.com/sustainlab-group/SatMAE','Temporal and multispectral satellite pretraining. Input compatibility and memory demands require investigation.'),
('R6','Lin and colleagues Focal Loss for Dense Object Detection','https://arxiv.org/abs/1708.02002','Optional imbalance-loss hypothesis; the original work concerns detection, so classification benefit must be tested.'),
('R7','PyTorch Automatic Mixed Precision','https://docs.pytorch.org/docs/stable/amp.html','Supported mixed precision as a conditional memory and throughput technique.'),
('R8','scikit learn Cross validation and common pitfalls','https://scikit-learn.org/stable/modules/cross_validation.html','Grouped evaluation of related observations. Also consult https://scikit-learn.org/stable/common_pitfalls for leakage-safe learned preprocessing.'),
('R9','scikit learn Probability calibration','https://scikit-learn.org/stable/modules/calibration.html','Reliability and calibration evaluation, separate from species-recognition quality.')]
for k,title,url,desc in refs:
    p(k+'  '+title);p(url);p(desc)

OUT.mkdir(parents=True,exist_ok=True)
target=OUT/'Tree Classification Project Analysis and Improvement Report.docx'
for style in doc.styles:
    for border in list(style.element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
for para in doc.paragraphs:
    for border in list(para._p.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
doc.save(target)
(OUT/'review/section_outline.json').write_text(json.dumps(pages,indent=2))
print(target)
print('Planned page sections:',len(pages))
print('Words:',sum(len(x.text.split()) for x in doc.paragraphs)+sum(len(c.text.split()) for t in doc.tables for r in t.rows for c in r.cells))
