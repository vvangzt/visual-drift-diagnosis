import zipfile
import shutil

src = r"D:\视觉大作业\VisionDrift\docs\VisionDrift_节点1选题报告_文档版.docx"
dst = r"D:\视觉大作业\VisionDrift\docs\VisionDrift_节点1选题报告_文档版_fixed2.docx"

replacements = {
    "word/styles.xml": [
        ('w:styleId="1"', 'w:styleId="Heading1"'),
        ('w:styleId="21"', 'w:styleId="Heading2"'),
        ('w:styleId="31"', 'w:styleId="Heading3"'),
        ('w:basedOn w:val="1"', 'w:basedOn w:val="Heading1"'),
    ],
    "word/document.xml": [
        ('w:pStyle w:val="1"', 'w:pStyle w:val="Heading1"'),
        ('w:pStyle w:val="21"', 'w:pStyle w:val="Heading2"'),
        ('w:pStyle w:val="31"', 'w:pStyle w:val="Heading3"'),
    ],
}

with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename in replacements:
            text = data.decode("utf-8")
            for old, new in replacements[item.filename]:
                text = text.replace(old, new)
            data = text.encode("utf-8")
        if item.filename == "word/settings.xml":
            text = data.decode("utf-8")
            if "<w:updateFields" not in text:
                text = text.replace("</w:settings>", '<w:updateFields w:val="true"/></w:settings>')
            data = text.encode("utf-8")
        zout.writestr(item, data)
print(dst)
