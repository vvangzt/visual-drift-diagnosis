import os
import win32com.client as win32

docx = r"D:\视觉大作业\VisionDrift\docs\VisionDrift_节点1选题报告_文档版.docx"
word = win32.DispatchEx("Word.Application")
word.Visible = False
word.DisplayAlerts = 0
try:
    doc = word.Documents.Open(docx, ReadOnly=False)
    doc.Fields.Update()
    if doc.TablesOfContents.Count > 0:
        doc.TablesOfContents(1).Update()
    doc.Repaginate()
    doc.Save()
    doc.Close(False)
    print("updated")
finally:
    word.Quit()
