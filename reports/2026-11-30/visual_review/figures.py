import json
from pathlib import Path

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).parent
WIDTH = 690
NAVY = HexColor('#294C68')
TEAL = HexColor('#00766E')
INK = HexColor('#172B3C')
MUTED = HexColor('#465D6D')
GRID = HexColor('#CBD6DF')
PALE = HexColor('#ECF3F8')

def write(c, x, y, label, size=12, bold=False, color=INK):
    c.setFillColor(color)
    c.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
    c.drawString(x, y, label)

def line(c, x1, y1, x2, y2, color=GRID):
    c.setStrokeColor(color)
    c.line(x1, y1, x2, y2)

def save(name, height, draw):
    pdf = HERE / (name + '.pdf')
    c = Canvas(str(pdf), pagesize=(WIDTH, height))
    c.setFillColor(white)
    c.rect(0, 0, WIDTH, height, stroke=0, fill=1)
    draw(c)
    c.save()
    with pdfium.PdfDocument(str(pdf)) as document:
        document[0].render(scale=3).to_pil().save(HERE / (name + '.png'))

def load(path):
    return json.loads(Path(path).read_text())

main = load('results/77fe202ea07f/evaluation.json')
old = load('results/fe2196406cec/evaluation.json')
resnet = load('results/resnet50/evaluation.json')

def horizontal_bars(name, heading, axis, labels, values, ceiling, ticks, formatter, height):
    def draw(c):
        write(c, 12, height-22, heading, 15, True)
        x0, x1, bottom = 226, 619, 34
        top = height-40
        for t in ticks:
            x = x0 + (x1-x0) * t / ceiling
            line(c, x, bottom, x, top)
            write(c, x-5, bottom-13, f'{t:,}', 10, color=MUTED)
        row = (top-bottom)/len(labels)
        for i,(label,value) in enumerate(zip(labels,values)):
            y = top-row*(i+.5)
            end = x0+(x1-x0)*value/ceiling
            write(c, 12, y-4, label, 11.6)
            c.setFillColor(NAVY)
            c.rect(x0, y-7, end-x0, 14, fill=1, stroke=0)
            write(c,end+6,y-4,formatter(value),10.7,True)
        write(c, x0, 5, axis, 11, color=MUTED)
    save(name, height, draw)

inventory = main['inventory']
after_audit = inventory['audited_images'] - sum(inventory['audit_exclusions'].values())
horizontal_bars('dataset_counts', 'How the image set was reduced', 'Image records (count)',
                ['Planet release', 'Passed the audit', 'After exact duplicates were removed', 'Five species used in the study'],
                [inventory['audited_images'], after_audit, after_audit-inventory['duplicates_removed_after_audit'], inventory['known_species_images']],
                25000, range(0,25001,5000), lambda v:f'{v:,}', 190)

horizontal_bars('deur', 'Deur et al. (2020)  |  Random Forest on WorldView-3',
                'Overall accuracy within their study (%)',
                ['Spectral information', 'Spectral information + GLCM variance'],
                [85,95],100,range(0,101,20),lambda v:f'{v:.0f}%',126)

def feature_groups(c):
    write(c, 12, 153, 'Four groups make up the 164-number image description', 15, True)
    features = [
        ('RGB', 57, ['Amounts of red,', 'green and blue']),
        ('HSV', 57, ['Hue, saturation', 'and brightness']),
        ('GLCM', 40, ['How grey levels', 'occur in pairs']),
        ('LBP', 10, ['Patterns around', 'individual pixels']),
    ]
    for i,(name,count,detail) in enumerate(features):
        x = 13+169*i
        c.setFillColor(PALE)
        c.roundRect(x, 15, 156, 113, 6, fill=1, stroke=0)
        write(c, x+13, 102, name, 12, True, NAVY)
        write(c, x+13, 71, str(count), 25, True)
        for j, label in enumerate(detail):
            write(c, x+13, 45-16*j, label, 11)
save('feature_groups', 174, feature_groups)

horizontal_bars('ablation', 'Which features helped the Random Forest?', 'Mean development accuracy across the same geographic folds (%)',
                ['RGB (57)', 'RGB + HSV (114)', 'RGB + HSV + GLCM (154)', 'RGB + HSV + LBP (124)', 'All four groups (164)'],
                [100*v['accuracy'] for v in main['ablations']], 50, range(0,51,10),
                lambda v:f'{v:.2f}%',226)

def comparison(c):
    write(c, 12, 283, 'Performance on the same 1,807 test images', 15, True)
    labels = ['Always guess Neem', 'Earlier 124-feature model', 'Extra Trees, 164 features', 'Limited ResNet-50']
    records = [main['baseline_test'], old['test'], main['test'], resnet['test']]
    panels = [
        ('Top-one accuracy (%)', 'accuracy', 100, [0,25,50,75,100], '.2f'),
        ('Balanced accuracy (%)', 'balanced_accuracy', 100, [0,25,50,75,100], '.2f'),
        ('Macro-F1 (0 to 1)', 'macro_f1', 1, [0,.25,.50,.75,1], '.3f'),
    ]
    for col,(heading,key,scale,ticks,fmt) in enumerate(panels):
        x0, width = 197+163*col, 125
        write(c,x0,244,heading,11.2,True)
        for t in ticks:
            x = x0+width*t/scale
            line(c,x,45,x,229)
            write(c,x-4,31,f'{t:g}',8.1,color=MUTED)
        for row,(label,record) in enumerate(zip(labels,records)):
            y = 205-44*row
            val = record[key]*scale
            end = x0+width*val/scale
            highlight = row==2
            if col == 0:
                write(c,12,y-4,label,11.8,highlight)
            c.setFillColor(TEAL if highlight else NAVY)
            c.rect(x0,y-8,end-x0,16,fill=1,stroke=0)
            write(c,end+4,y-4,format(val,fmt),10,highlight)
        if col==0:
            c.setDash(3,3)
            x=x0+width*.85
            line(c,x,45,x,229,TEAL)
            c.setDash()
    write(c,197,8,'Dashed line = 85% top-one goal',10,color=MUTED)
save('model_metrics',303,comparison)

size_groups = main['test_size_breakdown']
horizontal_bars('size_accuracy', 'Extra Trees accuracy by original crop size', 'Top-one accuracy (%)',
                ['Below 16 pixels (738 images)', 'At least 16 pixels (1,069 images)'],
                [100*size_groups[key]['accuracy'] for key in ['short_edge_below_16', 'short_edge_at_least_16']],
                100, range(0,101,20), lambda v:f'{v:.2f}%', 136)

def proposed_study(c):
    write(c, 12, 101, 'Proposed study in three steps', 15, True)
    stages = [
        ('1. Improve the data', ['Check species labels and', 'collect clearer crown crops.']),
        ('2. Compare models', ['Test all candidates on the', 'same geographic folds.']),
        ('3. Test on new sites', ['Freeze one candidate and', 'report errors by species.']),
    ]
    for i, (title, detail) in enumerate(stages):
        x = 12+226*i
        c.setFillColor(PALE)
        c.roundRect(x, 10, 213, 72, 5, fill=1, stroke=0)
        write(c,x+10,61,title,12,True,NAVY)
        for j, label in enumerate(detail):
            write(c,x+10,42-j*15,label,11)
        if i < len(stages)-1:
            line(c,x+215,47,x+224,47,NAVY)
            line(c,x+221,50,x+224,47,NAVY)
            line(c,x+221,44,x+224,47,NAVY)
save('proposed_study',121,proposed_study)
