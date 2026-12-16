const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { createInterface } = require("node:readline");
const { join } = require("node:path");

async function fit(page) {
  const widths = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
  assert.ok(widths[0]<=widths[1]+1, "Horizontal overflow: "+widths);
}
async function submitAndCheck(page) {
  const response = page.waitForResponse(r => r.url().endsWith('/predict') && r.request().method() === 'POST');
  await page.locator('#run').click();
  const result = await response;
  assert.equal(result.status(),200);
  const data = await result.json();
  await page.locator('#output:visible').waitFor();
  const check = data.routing_check;
  assert.ok(check && check.runner_up !== data.product);
  assert.equal(await page.locator('#product').innerText(),data.product);
  assert.equal(await page.locator('#runner-up').innerText(),check.runner_up);
  assert.ok(Math.abs((data.model_score-check.runner_up_score)-check.margin)<1e-6);
  assert.ok(check.margin+1e-9>=check.margin_low && check.margin<=check.margin_high+1e-9);
  assert.ok(check.reference_total>0 && check.reference_correct<=check.reference_total);
  for(const [id,score] of [['percent',data.model_score],['runner-percent',check.runner_up_score],['gap',check.margin]]) {
    const text=await page.locator('#'+id).innerText();
    const digits=text.match(/[0-9]+(?:[.][0-9]+)?/);
    assert.ok(digits && Math.abs(Number(digits[0])-score*100)<=0.51, 'UI score '+id+' differs from API: '+text);
  }
  const ref=(await page.locator('#reference-text').innerText()).replaceAll(',','');
  assert.ok(ref.includes(String(check.reference_total)), 'Validation sample size is absent: '+ref);
  assert.ok(ref.includes(String(check.reference_correct)) || [...ref.matchAll(/(\d+(?:\.\d+)?)%/g)].some(m=>Math.abs(Number(m[1])-100*check.reference_correct/check.reference_total)<0.51), 'Validation outcome count or accuracy is absent: '+ref);

  return data;
}

const {execFileSync}=require("node:child_process");
const pick=String.raw`
from pathlib import Path
import csv,json
csv.field_size_limit(10000000)
p=Path('data/splits.csv')
pred={r['complaint_id']:int(r['predicted_label']) for r in csv.DictReader(p.open()) if r['split']=='test'}
with Path('data/CCDB_Export_3_May_2021_through_October_2022.csv').open(encoding='utf-8-sig',newline='') as f:
 for row in csv.DictReader(f):
    s=row['Consumer complaint narrative']
    if row['Complaint ID'] in pred and 160<len(s)<450 and 'credit card' in s.lower():
        print(json.dumps([s,pred[row['Complaint ID']]]))
        break
`;
(async()=>{
 const [text,label]=JSON.parse(execFileSync(process.env.PYTHON||'python',['-c',pick],{encoding:'utf8'}));
 const browser=await chromium.launch({executablePath:process.env.CHROME_EXE,headless:true});
 try {
 const page=await browser.newPage({reducedMotion:'reduce'});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 for(const [width,height] of [[1440,960],[390,844]]) {
  await page.setViewportSize({width,height});
  await page.goto('http://127.0.0.1:'+(process.env.SMARTTRIAGE_PORT || '8080')+'/');
  await page.fill('#ticket',text);
  const data=await submitAndCheck(page);
  assert.equal(data.label_id,label);
  await fit(page);
  assert.ok(await page.locator('.effect').count()>0);
  assert.ok(await page.locator('#wrong').isVisible());
  assert.match(await page.innerText('#output'),/sentiment/i);
  assert.match(await page.innerText('#output'),/urgency/i);
  if(width===1440) await page.screenshot({path:'notebooks/04_application_validation/interface.png',fullPage:true,mask:[page.locator('#ticket'),page.locator('#annotation')],maskColor:'#e0e9ed'});
  await page.click('#reset');
  assert.equal(await page.inputValue('#ticket'),'');
  assert.ok(await page.locator('#output').isHidden());
  console.log(width,height,"passed");
 }
 assert.deepEqual(errors,[]);
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
