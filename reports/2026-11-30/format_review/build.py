from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches, Pt, RGBColor

out = Path('reports/2026-11-30')
assets = out / 'academic_review'
doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Inches(8.5), Inches(11)
section.top_margin, section.bottom_margin = Inches(.71), Inches(.65)
section.left_margin = section.right_margin = Inches(.79)
section.footer_distance = Inches(.32)
section.different_first_page_header_footer = True
for name in ['Normal', 'Title', 'Subtitle', 'Heading 1', 'Heading 2', 'Heading 3', 'Caption']:
    st = doc.styles[name]
    st.font.name = 'Times New Roman'
    st.font.color.rgb = RGBColor(0, 0, 0)
    st.font.size = Pt(11)
    st.paragraph_format.line_spacing = 1.12
    st.paragraph_format.space_after = Pt(7)
    for border in list(st.element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
for name, size in [('Title', 25), ('Heading 1', 18), ('Heading 2', 13), ('Heading 3', 11.5)]:
    st = doc.styles[name]
    st.font.size, st.font.bold = Pt(size), True
    st.paragraph_format.space_before = Pt(10)
    st.paragraph_format.space_after = Pt(7)
doc.styles['Caption'].font.size = Pt(9.5)
doc.styles['Caption'].font.italic = True
doc.styles['Caption'].font.bold = False
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
field = OxmlElement('w:fldSimple')
field.set(qn('w:instr'), 'PAGE')
footer._p.append(field)
doc.core_properties.title = 'Indian Aerial Tree Species Classification'
doc.core_properties.author = 'Vedant Shende, Prince Raj, Sarthak Maykal'
doc.core_properties.subject = 'Project report'

def p(value='', style=None):
    return doc.add_paragraph(value, style)

def centered(value, style=None, before=0, after=8):
    q = p(value, style)
    q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.space_before = Pt(before)
    q.paragraph_format.space_after = Pt(after)
    return q

def heading(value, level=2):
    return doc.add_heading(value, level)

def page(value):
    q = heading(value, 1)
    q.paragraph_format.page_break_before = True
    return q

def lead(label, body):
    q = p()
    q.add_run(label + ' ').bold = True
    q.add_run(body)

def figure(name, width, number, description, alt):
    q = centered('', after=3)
    q.paragraph_format.keep_with_next = True
    shape = q.add_run().add_picture(str(assets / (name + '.png')), width=Inches(width))
    shape._inline.docPr.set('descr', alt)
    p(f'Figure {number}. {description}', 'Caption')

def table(headers, data, widths, font=10.2):
    t = doc.add_table(rows=0, cols=len(headers))
    t.autofit = False
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for col, width in zip(t.columns, widths):
        col.width = Inches(width)
    for i, values in enumerate([headers] + data):
        row = t.add_row()
        rules = row._tr.get_or_add_trPr()
        rules.append(OxmlElement('w:cantSplit'))
        if i == 0:
            rules.append(OxmlElement('w:tblHeader'))
        for cell, width, value in zip(row.cells, widths, values):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.text = str(value)
            prop = cell._tc.get_or_add_tcPr()
            shade = OxmlElement('w:shd')
            shade.set(qn('w:fill'), 'E6ECF1' if i == 0 else 'F6F8FA' if i % 2 == 0 else 'FFFFFF')
            prop.append(shade)
            for q in cell.paragraphs:
                q.paragraph_format.space_before = Pt(4)
                q.paragraph_format.space_after = Pt(4)
                q.paragraph_format.line_spacing = 1.03
                for r in q.runs:
                    r.font.size = Pt(font)
                    r.bold = i == 0
    borders = OxmlElement('w:tblBorders')
    for loc in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        item = OxmlElement('w:' + loc)
        for k, v in [('val', 'single'), ('sz', '4'), ('color', 'D2D9DF')]:
            item.set(qn('w:' + k), v)
        borders.append(item)
    t._tbl.tblPr.append(borders)

def hyperlink(q, label, url):
    h = OxmlElement('w:hyperlink')
    h.set(qn('r:id'), q.part.relate_to(url, RT.HYPERLINK, is_external=True))
    r = OxmlElement('w:r')
    rpr = OxmlElement('w:rPr')
    color = OxmlElement('w:color')
    color.set(qn('w:val'), '294C68')
    rpr.append(color)
    r.append(rpr)
    t = OxmlElement('w:t')
    t.text = label
    r.append(t)
    h.append(r)
    q._p.append(h)

def equation(t):
    q = centered(t, after=6)
    q.runs[0].font.name = 'Cambria Math'

centered('BIRLA INSTITUTE OF TECHNOLOGY', before=21, after=5).runs[0].bold = True
centered('Mesra, Ranchi')
centered('PROJECT REPORT', before=65, after=14).runs[0].bold = True
centered('Indian Aerial Tree Species Classification', 'Title', before=5, after=10)
centered('A study of colour, texture and performance across locations', 'Subtitle', after=16)
centered('Submitted by', before=52, after=16).runs[0].bold = True
for name, roll in [('Vedant Shende', 'BTECH/10662/24'), ('Prince Raj', 'BTECH/10733/24'), ('Sarthak Maykal', 'BTECH/10874/24')]:
    centered(name, after=2).runs[0].bold = True
    centered(roll, after=13)
centered('30 November 2026', before=35)

page('Abstract and Contents')
p('We studied whether a model can identify five Indian tree species from small satellite images. Each image shows one crown, the top part of a tree seen from above. The best model in our comparison, Extra Trees, correctly identified 1,042 of 1,807 images in the geographic test. Its accuracy was 57.66%, compared with 54.51% from always guessing Neem. Khejri and Karanj were rarely identified correctly. A limited ResNet-50 run scored 44.11% overall and recognised more examples of both of those species. [1], [2], [3]')
p('The strongest evidence for improving the system points to clearer crown images, better label checks and more examples of each species across locations. An independently labelled geographic test is needed to assess the 85% goal. [2], [9]')
heading('Contents')
entries = [
    ('1  Introduction, Problem Formulation and Dataset Harmonisation', 3),
    ('2  Literature Survey', 4),
    ('3  Architecture and Feature Engineering', 5),
    ('     A  Multi-Domain Feature Engineering and Extraction', 5),
    ('     B  Cross-Domain and Cross-Geography Generalisation', 6),
    ('     C  Temporal and Contextual Stratification', 6),
    ('     D  Ablation and Sensitivity Studies', 7),
    ('4  Essential Evaluation Metrics', 7),
    ('5  Experimental Results', 8),
    ('6  Statistical and Explainability Validation', 9),
    ('7  Proposed Improvements and Conclusion', 10),
    ('References', 11),
]
for title, num in entries:
    q = p(f'{title}\t{num}')
    q.paragraph_format.tab_stops.add_tab_stop(Inches(6.88), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    q.paragraph_format.space_after = Pt(5)
heading('Figures')
p('1. System block diagram (p. 5)   2. Species mix by split (p. 6)\n3. Model accuracy (p. 8)   4. Confusion matrix (p. 9)')

page('1 Introduction, Problem Formulation and Dataset Harmonisation')
p('An overhead image can show the shape, colour and rough texture of a crown. Using these clues to identify species can help with tree surveys, but the useful clues depend on the sensor, the image resolution and the species present. Our experiment asks a narrow question. Can we identify the species of a tree when an image of its crown is already available? [1], [5]')
heading('Mathematical Problem Formulation')
p('Let xᵢ be the RGB image for tree i. RGB means red, green and blue. The reference label yᵢ is one of five species. The classifier f gives one score per class, and ŷᵢ is the class with the highest score. This is a single-label, five-class classification task. The location group is used to divide the data for evaluation. [2], [10], [14], [15]')
equation('ŷᵢ = arg max over c ∈ C of f꜀(xᵢ)     (1)   [2], [14]')
p('C is the set containing Neem, Babul, Coconut, Khejri and Karanj. The top-ranked prediction can also be marked uncertain when it falls below the system’s acceptance rule. [2], [10]')
heading('Dataset Harmonisation')
p('Planet’s Indian agroforestry release contains 23,156 tree examples. We used its SkySat RGB crops and joined the records by their published keys. Our audit excluded 9,048 records, primarily because of missing legacy metadata or unresolved label conflicts. Exact duplicate removal and the five-species filter left 9,077 images. Missing metadata and label disagreement are audit flags. The retained labels come from the dataset, with independent botanical verification still needed. [1], [2], [10]')
table(['Data component', 'How it was used'], [
    ('SkySat RGB crops', 'Image input for the reported classifiers. Native dimensions were retained for the image-quality analysis.'),
    ('Species labels and tree identifiers', 'Labels defined the target classes. Identifiers supported matching and duplicate checks.'),
    ('Location and geographic group', 'Used to keep related images together in the data split.'),
    ('Sentinel-1, Sentinel-2 and PlanetScope', 'Available as linked time series. Seasonal and multisensor comparisons are proposed.'),
], [2.28, 4.64])
p('Table 1. Inputs and metadata from the Planet release and their role in this project. [1], [2], [10]', 'Caption')

page('2 Literature Survey')
p('The five papers below were discussed during the project. Each addresses one choice we faced, including the sensor, feature set or way of testing across locations.')
lead('Fassnacht and colleagues (2016).', 'This review examined how tree species have been mapped with different sensors and algorithms. A practical point for our study is that image scale and the choice of species matter alongside the model. This helps explain why changing the classifier alone might produce a limited gain. [5]')
lead('Deur, Gašparović and Balenović (2020).', 'They used very high spatial resolution WorldView-3 imagery in a mixed deciduous forest. Their Random Forest overall accuracy increased from 85% to 95% when they added a selected texture feature to spectral information. Their assessment included three tree species and three other cover classes. It supports testing texture, with a different sensor and class set from ours. [6]')
lead('Yang and colleagues (2019).', 'They compared combinations of features from several sensors. Adding the tested grey-level co-occurrence matrix features to the spectral combination did not increase species classification accuracy in their comparison. Along with Deur’s result, this gives a reason to measure the value of texture on our own data. [7]')
lead('Xu and colleagues (2020).', 'They used drone imagery and three-dimensional point clouds to classify eight dominant species in a subtropical forest. Their strongest feature combination used spectral, texture and structural measurements and reached 80.20% overall accuracy. The result motivates a future comparison with crown shape or height when suitable measurements are available. [8]')
lead('Roberts and colleagues (2017).', 'They examined ways to test models when observations are related in space or time. Their recommendations support holding back groups of nearby observations together. We use that idea by keeping geographic groups apart during training and evaluation. [9], [10]')
heading('How the papers informed this study')
p('The literature led us to compare feature groups on the same development folds and test on separate geographic groups. It also suggests a path forward if RGB alone is too limited. Better imagery and new sources of information can be tested alongside the existing model under the same evaluation rules. The published percentages above describe the original studies. [5]–[10]')

page('3 Architecture and Feature Engineering')
heading('A  Multi-Domain Feature Engineering and Extraction')
p('Here the feature domains are colour and texture. A handcrafted feature is a number we calculate from an image using a fixed rule. The main pipeline turns one image into 164 numbers that describe the amount of each colour and how neighbouring pixels are arranged. [10]–[13], [15]')
table(['Feature group', 'Plain-language description', 'Count'], [
    ('RGB', 'Red, green and blue. Each channel gives a 16-bin histogram plus mean, standard deviation and median.', 57),
    ('HSV', 'Hue, saturation and value represent colour type, intensity of colour and brightness. The same summaries are used.', 57),
    ('GLCM', 'Counts grey-level pairs at set distances and directions. Five measures summarise each of eight settings.', 40),
    ('LBP', 'Compares a pixel with its neighbours and counts recurring local patterns.', 10),
], [1.20, 5.00, .72])
p('Table 2. Feature groups in the implemented extractor. GLCM means grey-level co-occurrence matrix. LBP means local binary patterns. [10]–[13]', 'Caption')
equation('3 × (16 + 3) + 3 × (16 + 3) + 5 × 2 × 4 + 10 = 164     (2)   [10]')
figure('pipeline', 5.94, 1, 'Original block diagram of the implemented pipeline, drawn from the project audit, splitter, feature code, training script and dashboard. [10]', 'RGB crown crops pass through audit and grouping, feature extraction, model comparison, validation and the Streamlit predictor.')
p('A Random Forest combines predictions from several decision trees. Extra Trees adds randomness to the choices of split points. The selected Extra Trees run used 300 trees. The separate ResNet-50 experiment instead learned from the pixel images using a pretrained residual network. [2], [3], [16]–[18]')

page('B  Cross-Domain and Cross-Geography Generalisation')
p('Generalisation means how well a model works on new cases. Here we study it across locations within India. Trees that share identifiers or identical images, lie within 50 metres, or have overlapping image footprints can be linked into the same geographic group. Entire groups were assigned to one partition. The resulting split included 5,828 training, 1,442 validation and 1,807 test images. Three grouped development folds were used inside training for model comparisons. [2], [9], [10]')
figure('distribution', 6.2, 2, 'Original chart from the saved class counts. Bars show each species as a percentage of its own partition. [2]', 'Grouped bars comparing class shares across training, validation and test. Neem is the largest class in every partition.')
p('Karanj made up 4.1% of training images and 21.0% of validation images. Neem accounted for 54.5% of test images. These changes in the mix of species are one example of distribution shift, where the data the model sees at evaluation differs from what it saw during training. A future transfer study could measure how a model trained on one region or sensor performs on another before and after limited fine-tuning. [2], [5], [9], [18]')
heading('C  Temporal and Contextual Stratification')
p('Stratification means looking at results in meaningful groups. We already compare groups by location and native crop size, which is the size recorded before any resizing. Seasonal and time-of-day comparisons remain future work. For seasonal tests, we would first check the acquisition dates, data completeness and whether several trees share a sensor pixel. Paired views of one tree would stay within the same split. [1], [2], [9], [10]')

page('D  Ablation and Sensitivity Studies')
p('An ablation removes or changes one part of a system to see what difference it makes. Sensitivity analysis asks how results change when an input or setting changes. Our feature ablation held the Random Forest comparison and training folds fixed while changing which groups of features were used. The later experiments varied image processing, class weights and model combinations. [2], [4], [10]')
table(['Feature groups in the Random Forest ablation', 'Features', 'Development accuracy'], [
    ('RGB', '57', '36.10%'),
    ('RGB + HSV', '114', '36.76%'),
    ('RGB + HSV + GLCM', '154', '38.30%'),
    ('RGB + HSV + LBP', '124', '37.03%'),
    ('All four groups', '164', '37.95%'),
], [3.84, .86, 2.22])
p('Table 3. Mean accuracy across grouped development folds for the fixed Random Forest ablation. The tuned Extra Trees test result comes from a separate comparison. [2]', 'Caption')
p('On the repeatedly inspected validation partition, mild colour correction improved accuracy from 28.57% to 29.82%. Adding a label-consistency weight brought it to 29.96%. Class weighting reduced accuracy to 26.77% while moving macro-F1 from 0.181 to 0.223. The mixed ensemble reached 29.13%. Rotation and tighter centre crops produced no development accuracy gain in the tested settings. [4]')
heading('4 Essential Evaluation Metrics', 1)
p('Accuracy is the fraction of images whose first guess matches the reference label. Recall is the fraction of actual examples of a species found by the model. Precision is the fraction of predictions for a species that are correct. Balanced accuracy averages recall across species, and macro-F1 averages the F1 score across species. Both give each species equal weight. [14]')
equation('Accuracy = correct first guesses ÷ all evaluated images     (3)   [14]')
equation('F1 = 2 × precision × recall ÷ (precision + recall)     (4)   [14]')
p('A confusion matrix shows which species are mistaken for others. Coverage is the share of inputs that pass the acceptance rule. Accuracy among accepted inputs should be read together with coverage. Runtime and model size are reported separately as practical measures of the system. [2], [10], [14]')

page('5 Experimental Results')
figure('models', 6.2, 3, 'Original chart comparing top-one accuracy on the historical 1,807-image test. The dashed line represents the project goal. [2], [3]', 'The majority guess reached 54.51 percent, the earlier model 48.31 percent, Extra Trees 57.66 percent, and the limited ResNet 44.11 percent.')
table(['System', 'Top-one accuracy', 'Balanced accuracy', 'Macro-F1'], [
    ('Always guess Neem', '54.51%', '20.00%', '0.141'),
    ('Earlier 124-feature model', '48.31%', '31.65%', '0.307'),
    ('Extra Trees, 164 features', '57.66%', '30.83%', '0.318'),
    ('Limited ResNet-50', '44.11%', '31.37%', '0.317'),
], [2.91, 1.30, 1.60, 1.11])
p('Table 4. Saved results on the same historical geographic test. [2], [3]', 'Caption')
p('Extra Trees got 57 more images right than the majority guess. Its balanced accuracy of 30.83% shows that success varied widely by species. ResNet-50 had lower overall accuracy but found six Karanj examples and ten Khejri examples, compared with one and zero for Extra Trees. The ResNet comparison used 96 × 96 inputs and limited fine-tuning. A Vision Transformer, which reads an image as a series of patches, has no completed project result. [2], [3], [18], [19]')
p('The Extra Trees test accuracy was 54.20% on 738 images below 16 pixels on the shorter side and 60.06% on the remaining 1,069 images. These groups also differ in their species and locations. The saved model file was 15.14 MB. Its 95th-percentile warm inference time was 35.74 ms across 30 already decoded crops. The acceptance threshold produced zero accepted test predictions, so accepted accuracy was undefined. [2]')

page('6 Statistical and Explainability Validation')
figure('confusion', 6.2, 4, 'Original heatmap using counts from the saved Extra Trees confusion matrix. Darker cells represent larger shares within each reference row. [2], [14]', 'The largest off-diagonal counts are Babul predicted as Neem, 341, and Neem predicted as Babul, 174.')
heading('What went right')
p('The project has a working audit, geographic split, feature extractor, classifier and dashboard. The majority guess gave us a simple comparison. The class-level results exposed weaknesses that overall accuracy would have hidden. [2], [10], [14]')
heading('What went wrong')
p('Neem and Babul were mistaken for each other 515 times. The model correctly identified just 1 of 38 Karanj images and 0 of 60 Khejri images. About 68% of the audited crops were below 16 pixels on the shorter side. Small crowns can leave very few pixels for texture, and unresolved label conflicts reduce the amount of usable data. We cannot tell how much of the error came from each of these factors using these runs alone. [2], [4], [5]')
heading('Planned statistical and explainability checks')
p('The comparisons are descriptive because the historical holdouts have already been inspected. Future comparisons would repeat training with fixed geographic folds and several seeds, reporting variation across sites. Resampling whole sites can help assess uncertainty when enough independent groups are available. SHAP assigns contributions to model inputs for a prediction. A future analysis could use it to inspect predictions and check whether the model relies on background patterns or useful crown features. [2], [4], [9], [20]')

page('7 Proposed Improvements and Conclusion')
heading('Better data and clearer images')
p('The first priority is a small set of clear crown images with species labels checked independently. We would record which tree, site, image and reviewer each example came from. Our first collection would focus on Neem and Babul because they account for most mistakes, while also covering Khejri and Karanj in more places. A useful early comparison is to run the existing model on the current images and on clearer images of comparable trees. [1], [2], [5], [8]')
heading('Models that can use different clues')
p('After improving the data, we would keep the 164-feature system as a baseline and compare it with a properly tuned small ResNet and a pretrained Vision Transformer. Pretraining means starting with a model that already learned image patterns from another dataset. An ensemble would be tested if the candidates make different mistakes, by averaging their class scores on a development comparison. Seasonal information and crown structure could also be tested if those measurements can be linked to the same trees. [1], [2], [4], [8], [16]–[19]')
heading('An independent test of the 85% goal')
p('On a test of 1,807 images, reaching 85% would require 1,536 correct predictions. That is 494 more than the current 1,042 correct. Even if the remaining 97 Khejri and Karanj errors were fixed while everything else stayed the same, total accuracy would be 63.03%. That is why we would work on the Neem and Babul confusion as well. These calculations describe the size of the gap on the historical test. [2], [14]')
p('For the next evaluation we would reserve new locations before model development, check the reference labels and report accuracy, balanced accuracy, macro-F1 and recall for every species. The target applies to the full eligible test set. Coverage and accepted accuracy would describe the separate uncertainty decision. [2], [9], [10], [14]')
heading('Conclusion')
p('We built a working system for identifying five species from overhead crown crops and tested it on separate locations. The current model does better than always guessing Neem, but makes too many mistakes on several species. Better images and labels give us the clearest next experiment. The 85% goal remains open until it can be measured on a new geographic test. [2], [4], [9]')

page('References')
refs = [
    ('Planet. Agroforestry Tree Species Identification (India, Multimodal). Source Cooperative, 2026. CC BY-NC 4.0.', 'Dataset', 'https://source.coop/planet/agroforestry-tree-species-identification-india'),
    ('Project records. Full image audit and Extra Trees evaluation, run 77fe202ea07f. results/full_audit.json and results/77fe202ea07f/{evaluation,splits}.json.', '', ''),
    ('Project records. Historical comparisons. results/fe2196406cec/evaluation.json and results/resnet50/evaluation.json.', '', ''),
    ('Project records. PROGRESS_UPDATE.md and results/{validation_improvements_164,label_consistency_164,geographic_ensemble_164,orientation_164}.json. Crop ablation at results/crop_experiment_164/metrics.json.', '', ''),
    ('F. E. Fassnacht et al. Review of studies on tree species classification from remotely sensed data. Remote Sens. Environ., 186, 64–87, 2016.', 'doi:10.1016/j.rse.2016.08.013', 'https://elib.dlr.de/109131/'),
    ('M. Deur, M. Gašparović, and I. Balenović. Tree species classification in mixed deciduous forests using very high spatial resolution satellite imagery and machine learning methods. Remote Sens., 12(23), 3926, 2020.', 'doi:10.3390/rs12233926', 'https://doi.org/10.3390/rs12233926'),
    ('G. Yang, Y. Zhao, B. Li, Y. Ma, R. Li, J. Jing, and Y. Dian. Tree species classification by employing multiple features acquired from integrated sensors. J. Sensors, 2019, 3247946.', 'doi:10.1155/2019/3247946', 'https://doi.org/10.1155/2019/3247946'),
    ('Z. Xu et al. Tree species classification using UAS-based digital aerial photogrammetry point clouds and multispectral imageries in subtropical natural forests. Int. J. Appl. Earth Obs. Geoinf., 92, 102173, 2020.', 'doi:10.1016/j.jag.2020.102173', 'https://doi.org/10.1016/j.jag.2020.102173'),
    ('D. R. Roberts et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography, 40(8), 913–929, 2017.', 'doi:10.1111/ecog.02881', 'https://doi.org/10.1111/ecog.02881'),
    ('Project source. src/tree_classifier/{audit,splits,features,train,predict}.py and app.py. Image audit, group splitting, feature extraction, scoring and dashboard.', '', ''),
    ('R. M. Haralick, K. Shanmugam, and I. Dinstein. Textural features for image classification. IEEE Trans. Syst. Man Cybern., SMC-3(6), 610–621, 1973.', 'doi:10.1109/TSMC.1973.4309314', 'https://doi.org/10.1109/TSMC.1973.4309314'),
    ('T. Ojala, M. Pietikäinen, and T. Mäenpää. Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. IEEE TPAMI, 24(7), 971–987, 2002.', 'doi:10.1109/TPAMI.2002.1017623', 'https://doi.org/10.1109/TPAMI.2002.1017623'),
    ('scikit-image. Feature extraction API, including GLCM and local binary patterns.', 'Documentation', 'https://scikit-image.org/docs/stable/api/skimage.feature.html'),
    ('scikit-learn. Metrics and scoring: quantifying the quality of predictions.', 'Documentation', 'https://scikit-learn.org/stable/modules/model_evaluation.html'),
    ('scikit-image. Colour space conversion API, including RGB to HSV.', 'Documentation', 'https://scikit-image.org/docs/stable/api/skimage.color.html'),
    ('L. Breiman. Random forests. Mach. Learn., 45, 5–32, 2001.', 'doi:10.1023/A:1010933404324', 'https://doi.org/10.1023/A:1010933404324'),
    ('P. Geurts, D. Ernst, and L. Wehenkel. Extremely randomized trees. Mach. Learn., 63, 3–42, 2006.', 'doi:10.1007/s10994-006-6226-1', 'https://doi.org/10.1007/s10994-006-6226-1'),
    ('K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition. CVPR, 2016.', 'arXiv:1512.03385', 'https://arxiv.org/abs/1512.03385'),
    ('A. Dosovitskiy et al. An image is worth 16×16 words: Transformers for image recognition at scale. ICLR, 2021.', 'arXiv:2010.11929', 'https://arxiv.org/abs/2010.11929'),
    ('S. M. Lundberg and S.-I. Lee. A unified approach to interpreting model predictions. NeurIPS, 2017.', 'arXiv:1705.07874', 'https://arxiv.org/abs/1705.07874'),
]
for index, (description, label, url) in enumerate(refs, 1):
    q = p(f'[{index}]  {description}')
    q.paragraph_format.left_indent = Inches(.31)
    q.paragraph_format.first_line_indent = Inches(-.31)
    q.paragraph_format.space_after = Pt(5)
    q.paragraph_format.line_spacing = 1.02
    for r in q.runs:
        r.font.size = Pt(9.8)
    if url:
        q.add_run(' ').font.size = Pt(9.8)
        hyperlink(q, label, url)
        h = q._p[-1]
        props = h[0][0]
        sz = OxmlElement('w:sz')
        sz.set(qn('w:val'), '20')
        props.append(sz)

target = out / 'Indian Aerial Tree Species Classification - Project Report.docx'
doc.save(target)
print(target)
