import webbrowser
import os

html = """<!DOCTYPE html>
<html>
<head><title>Test</title></head>
<body style="background:navy;color:white;font-size:30px;padding:50px">
<h1>✅ Calculator is Working!</h1>
<p>If you can see this, the web version will work!</p>
</body>
</html>"""

with open('test.html', 'w') as f:
    f.write(html)

webbrowser.open('test.html')
print('Done!')