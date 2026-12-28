# Как считали. Пути /tmp это машина, где мерили: поправь под себя.
"""Какой код вообще может вызвать живой бот. По именам, с запасом: всё, что упомянуто из живого, живое."""
import ast,glob,collections as C,json,re
F={};mod_top={};byname=C.defaultdict(set);doc={};lines={}
for p in sorted(glob.glob('src/debilgi/**/*.py',recursive=True)):
    m=p[4:-3].replace('/','.');src=open(p).read();t=ast.parse(src);doc[m]=(ast.get_docstring(t) or '').strip();lines[m]=src.count('\n')
    def names(n):
        o=set()
        for x in ast.walk(n):
            if isinstance(x,ast.Name):o.add(x.id)
            elif isinstance(x,ast.Attribute):o.add(x.attr)
            elif isinstance(x,ast.alias):o.add(x.name.split('.')[-1]);
            elif isinstance(x,ast.Constant) and isinstance(x.value,str) and x.value.isidentifier():o.add(x.value)
        return o
    def imps(n):
        o=set()
        for x in ast.walk(n):
            if isinstance(x,ast.ImportFrom) and x.module and x.module.startswith('debilgi'):
                o.add(x.module)
                for a in x.names:o.add(x.module+'.'+a.name)
            elif isinstance(x,ast.Import):o|={a.name for a in x.names}
        return o
    top=[]
    def visit(body,cls):
        for n in body:
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
                k=(m,(cls+'.' if cls else '')+n.name,n.lineno);F[k]=(names(n)-{n.name},imps(n),n.end_lineno-n.lineno+1,cls);byname[n.name].add(k)
            elif isinstance(n,ast.ClassDef):
                visit(n.body,n.name)
                k=(m,n.name,n.lineno);F[k]=(names(ast.Module([b for b in n.body if not isinstance(b,(ast.FunctionDef,ast.AsyncFunctionDef))]+[ast.Expr(x) for x in n.bases+n.decorator_list],[])),set(),0,None);byname[n.name].add(k)
            else:top.append(n)
    visit(t.body,None);T=ast.Module(top,[]);mod_top[m]=(names(ast.Module([x for x in top if not isinstance(x,(ast.Import,ast.ImportFrom))],[])),imps(T))
live=set();ml=set();q=[]
def addm(m):
    if m in mod_top and m not in ml:
        ml.add(m);q.append(('m',m))
addm('debilgi.main');q+= [('f',k) for k in byname['main'] if k[0]=='debilgi.main']
used=set();fl=set()
def use(ns):
    for x in ns:
        if x not in used:
            used.add(x)
            for k in byname.get(x,()):
                pend.add(k)
pend=set()
while q or True:
    while q:
        kind,x=q.pop()
        if kind=='m':n,i=mod_top[x]
        else:
            if x in fl:continue
            fl.add(x);n,i=F[x][0],F[x][1]
        for a in i:
            while a:
                addm(a);a=a.rpartition('.')[0]
        use(n)
    go=[k for k in pend if k not in fl and k[0] in ml]
    go+=[k for k in F if k not in fl and k[0] in ml and F[k][3] and k[1].split('.')[-1].startswith('__')]
    if not go:break
    q+=[('f',k) for k in go]
res={}
for m in mod_top:
    fs=[k for k in F if k[0]==m and F[k][2]];L=sum(F[k][2] for k in fs);D=[k for k in fs if k not in fl]
    res[m]=dict(lines=lines[m],reach=m in ml,fn=len(fs),dead=[(k[1],F[k][2]) for k in D],deadlines=sum(F[k][2] for k in D),doc=doc[m][:900])
json.dump(res,open('/tmp/s/au_static.json','w'),ensure_ascii=False)
print('модулей',len(res),'недостижимых',[ (m[8:],r['lines']) for m,r in res.items() if not r['reach']])
print('мёртвых строк в живых модулях',sum(r['deadlines'] for r in res.values() if r['reach']))
print(sorted([(r['deadlines'],m[8:],[d[0] for d in r['dead']][:6]) for m,r in res.items() if r['reach'] and r['deadlines']>25],reverse=True)[:40])
