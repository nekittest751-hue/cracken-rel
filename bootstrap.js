'use strict';

const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');

const root = __dirname;
const partsDir = path.join(root, '.cracken');
const partNames = ['part-00.txt', 'part-01.txt', 'part-02.txt', 'part-03.txt', 'part-04.txt'];
const encoded = partNames.map(name => fs.readFileSync(path.join(partsDir, name), 'utf8').trim()).join('');
const files = JSON.parse(zlib.gunzipSync(Buffer.from(encoded, 'base64')).toString('utf8'));

for (const [relative, content] of Object.entries(files)) {
  const destination = path.resolve(root, relative);
  if (!destination.startsWith(root + path.sep)) throw new Error('Invalid bundled path: ' + relative);
  fs.mkdirSync(path.dirname(destination), { recursive: true });
  if (!fs.existsSync(destination)) fs.writeFileSync(destination, content, 'utf8');
}
console.log('Cracken source restored: ' + Object.keys(files).length + ' files.');
