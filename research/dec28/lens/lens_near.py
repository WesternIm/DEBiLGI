def near(a,b):                      # то же слово в другой форме: общее начало
    a,b=a.lower(),b.lower();n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return a==b or n>=4 and n>=.6*max(len(a),len(b))
