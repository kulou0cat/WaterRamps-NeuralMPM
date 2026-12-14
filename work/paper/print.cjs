const path=require('path'), {pathToFileURL}=require('url'),{chromium}=require('playwright');
(async()=>{
const b=await chromium.launch({channel:'chrome',headless:true});
try{
const page=await b.newPage();
await page.goto(pathToFileURL(path.join(__dirname,'report.html')).href);
await page.emulateMedia({media:'print'});
console.log(await page.evaluate(async()=>{await document.fonts.ready;return [...document.querySelectorAll('section')].map(p=>{let m=p.querySelector('main').getBoundingClientRect(),f=p.querySelector('footer').getBoundingClientRect();return [Math.round(f.top-m.bottom),Math.round(m.height),p.querySelector('h1,h2').offsetHeight,p.scrollWidth]})}));
await page.pdf({path:path.resolve(__dirname,'report.pdf'),preferCSSPageSize:true,printBackground:true,tagged:true})
}finally{await b.close()}
})()
