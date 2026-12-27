import sys,time,random
from tree import *
U=__import__('os').environ.get('DEBILGI_LAB','/tmp')+'/ud/';job=sys.argv[1];T0=time.time()
if job!='zh':
    if job=='ru3':
        tr=words(sents(sorted(glob.glob(U+'UD_Russian-SynTagRus/*train*.conllu'))));te=words(sents(sorted(glob.glob(U+'UD_Russian-Taiga/*-test.conllu')+glob.glob(U+'UD_Russian-Taiga/*-dev.conllu'))))
    elif job=='ru':
        tr=words(sents([U+'UD_Russian-SynTagRus/ru_syntagrus-ud-train-a.conllu']));te=words(sents(sorted(glob.glob(U+'UD_Russian-Taiga/*-test.conllu')+glob.glob(U+'UD_Russian-Taiga/*-dev.conllu'))))
    elif job=='tr':
        tr=words(sents([U+'UD_Turkish-BOUN/tr_boun-ud-train.conllu']));te=words(sents([U+'UD_Turkish-IMST/tr_imst-ud-test.conllu',U+'UD_Turkish-IMST/tr_imst-ud-dev.conllu']))
    elif job=='en':
        tr=words(sents([U+'UD_English-EWT/en_ewt-ud-train.conllu']));te=words(sents([U+'UD_English-EWT/en_ewt-ud-test.conllu']))
    else:
        a=list(sents([U+'UD_Kazakh-KTB/kk_ktb-ud-test.conllu']));k=len(a)*4//5;tr=words(a[:k]);te=words(a[k:])
    lem={l for v in tr.values() for l in v}
    ex=[('^'+f,len(f)+1,script(f,l)) for f,v in tr.items() for l in v]
    t,order,need,kept=learn(ex)
    new=[(f,v) for f,v in te.items() if f not in tr];fresh=[(f,v) for f,v in new if not v&lem]
    def sc(g,S): return f"{sum(g(f) in v for f,v in S)}/{len(S)} = {100*sum(g(f) in v for f,v in S)/max(1,len(S)):.0f}%"
    tree=lambda f:undo(f,ask(t,('^'+f,len(f)+1),order,need))
    top=t[''].most_common(1)[0][0]
    print(job,'учебных форм',len(tr),'| куда смотрит',order,'| случаев на исключение',need,'| адресов',kept,'| узлов без сжатия',len(t))
    print('  новые формы: адреса',sc(tree,new),'| одно общее правило',sc(lambda f:undo(f,top),new))
    print('  новые слова: адреса',sc(tree,fresh),'| одно общее правило',sc(lambda f:undo(f,top),fresh))
    if job[:2]=='ru':
        import pymorphy3;m=pymorphy3.MorphAnalyzer();p=lambda f:norm(m.parse(f)[0].normal_form)
        print('  pymorphy3: новые формы',sc(p,new),'| новые слова',sc(p,fresh))
        out=[x for x in new if not m.word_is_known(x[0])];print('  которых нет в словаре pymorphy3: адреса',sc(tree,out),'| он сам',sc(p,out))
    bad=[(f,tree(f),'/'.join(v)) for f,v in new if tree(f) not in v];random.Random(1).shuffle(bad);print('  промахи',bad[:8])
else:
    Z=U+'UD_Chinese-GSDSimp/zh_gsdsimp-ud-'
    tr=[[w[0] for w in s] for s in sents([Z+'train.conllu'])];te=[[w[0] for w in s] for s in sents([Z+'test.conllu'])]
    def ex(ss):
        for s in ss:
            x=''.join(s);cuts=set();n=0
            for w in s: n+=len(w);cuts.add(n)
            for i in range(1,len(x)): yield (x,i,i in cuts)
    t,order,need,kept=learn(ex(tr));D={w for s in tr for w in s}
    def spans(ws):
        n=0;o=set()
        for w in ws:o.add((n,n+len(w)));n+=len(w)
        return o
    def tree(x):
        o=[];b=0
        for i in range(1,len(x)):
            if ask(t,(x,i),order,need): o.append(x[b:i]);b=i
        return o+[x[b:]]
    def longest(x):
        o=[];i=0
        while i<len(x):
            for n in range(min(8,len(x)-i),0,-1):
                if n==1 or x[i:i+n] in D: o.append(x[i:i+n]);i+=n;break
        return o
    print('zh учебных строк',len(tr),'| куда смотрит',order,'| случаев на исключение',need,'| адресов',kept,'| узлов без сжатия',len(t))
    for name,g in (('адреса',tree),('резать каждый знак',list),('словарь, самое длинное',longest)):
        h=a=b=on=oh=0
        for s in te:
            G=spans(s);P=spans(g(''.join(s)));h+=len(G&P);a+=len(G);b+=len(P);n=0
            for w in s:
                if w not in D: on+=1;oh+=(n,n+len(w)) in P
                n+=len(w)
        print(f'  {name}: F1 {200*h/(a+b):.1f}% | новых слов поймал {oh}/{on} = {100*oh/on:.0f}%')
    x=''.join(te[3]);print('  пример:',' '.join(tree(x)),'\n  надо:  ',' '.join(te[3]))
print('  секунд',round(time.time()-T0))
