const path=require('path'), {pathToFileURL}=require('url'),{chromium}=require('playwright');
(async()=>{const b=await chromium.launch({channel:'chrome',headless:true});
try{const page=await b.newPage({viewport:{width:1100,height:1300},deviceScaleFactor:3});
await page.goto(pathToFileURL(path.resolve('work/paper/report.html')).href);
await page.emulateMedia({media:'print'});
await page.evaluate(async()=>{await document.fonts.ready;document.querySelectorAll('figcaption').forEach(d=>d.remove());});
for(let i=0;i<7;i++){let f=page.locator("figure").nth(i);console.log(await f.boundingBox());await f.screenshot({path:'work/word/fig'+(i+1)+'.png'});}
}finally{await b.close()}})()
