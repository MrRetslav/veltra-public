"""Real-task test set. Every task has an automatic check; code/SQL checks are validated
against a reference solution (python3 run.py --selftest)."""
import json, random, re, sqlite3

TASKS = []
def add(cat, tid, prompt, kind, max_tokens=500, **kw):
    max_tokens = {'math': 2500, 'code': 2000, 'longctx': 2000}.get(cat, max(max_tokens, 1000))
    TASKS.append(dict(cat=cat, id=f"{cat}-{tid}", prompt=prompt, kind=kind, max_tokens=max_tokens, **kw))

# ---------------------------------------------------------------- code (run against asserts)
CODE = [
("two_sum","two_sum(nums, target): return the indices [i, j] with i<j of two numbers that add up to target.",
 "def two_sum(n,t):\n d={}\n for i,x in enumerate(n):\n  if t-x in d: return [d[t-x],i]\n  d[x]=i",
 ["two_sum([2,7,11,15],9)==[0,1]","two_sum([3,2,4],6)==[1,2]","two_sum([3,3],6)==[0,1]","two_sum([-1,5,9,-8],1)==[2,3]"]),
("roman","roman_to_int(s): convert a Roman numeral to an integer.",
 "def roman_to_int(s):\n v=dict(I=1,V=5,X=10,L=50,C=100,D=500,M=1000);r=p=0\n for c in reversed(s):\n  x=v[c];r+=-x if x<p else x;p=max(p,x)\n return r",
 ["roman_to_int('III')==3","roman_to_int('XIV')==14","roman_to_int('MCMXCIV')==1994","roman_to_int('CDXLIV')==444"]),
("int_roman","int_to_roman(n): convert an integer 1..3999 to a Roman numeral.",
 "def int_to_roman(n):\n r=''\n for v,s in [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]:\n  while n>=v: r+=s;n-=v\n return r",
 ["int_to_roman(1994)=='MCMXCIV'","int_to_roman(4)=='IV'","int_to_roman(3999)=='MMMCMXCIX'","int_to_roman(2026)=='MMXXVI'"]),
("merge_iv","merge_intervals(iv): merge overlapping or touching [start,end] intervals and return them sorted.",
 "def merge_intervals(iv):\n o=[]\n for s,e in sorted(iv):\n  if o and s<=o[-1][1]: o[-1][1]=max(o[-1][1],e)\n  else:o.append([s,e])\n return o",
 ["[list(x) for x in merge_intervals([[1,3],[2,6],[8,10],[15,18]])]==[[1,6],[8,10],[15,18]]","[list(x) for x in merge_intervals([[1,4],[4,5]])]==[[1,5]]","[list(x) for x in merge_intervals([])]==[]","[list(x) for x in merge_intervals([[5,7],[1,10]])]==[[1,10]]"]),
("parens","is_valid(s): s contains only ()[]{} ; return True if every bracket is correctly matched and nested.",
 "def is_valid(s):\n st=[];m={')':'(',']':'[','}':'{'}\n for c in s:\n  if c in m:\n   if not st or st.pop()!=m[c]: return False\n  else: st.append(c)\n return not st",
 ["is_valid('()[]{}') is True","is_valid('(]') is False","is_valid('([{}])') is True","is_valid('((') is False","is_valid(')') is False","is_valid('') is True"]),
("lcs","lcs_length(a, b): length of the longest common subsequence of two strings.",
 "def lcs_length(a,b):\n d=[0]*(len(b)+1)\n for x in a:\n  p=0\n  for j,y in enumerate(b,1):\n   t=d[j];d[j]=p+1 if x==y else max(d[j],d[j-1]);p=t\n return d[-1]",
 ["lcs_length('abcde','ace')==3","lcs_length('abc','def')==0","lcs_length('','a')==0","lcs_length('AGGTAB','GXTXAYB')==4"]),
("edit","edit_distance(a, b): Levenshtein distance between two strings.",
 "def edit_distance(a,b):\n d=list(range(len(b)+1))\n for i,x in enumerate(a,1):\n  p=d[0];d[0]=i\n  for j,y in enumerate(b,1):\n   t=d[j];d[j]=min(d[j]+1,d[j-1]+1,p+(x!=y));p=t\n return d[-1]",
 ["edit_distance('kitten','sitting')==3","edit_distance('','abc')==3","edit_distance('flaw','lawn')==2","edit_distance('same','same')==0"]),
("coin","coin_change(coins, amount): fewest coins that sum to amount, or -1 if impossible.",
 "def coin_change(c,a):\n d=[0]+[10**9]*a\n for i in range(1,a+1):\n  for x in c:\n   if x<=i:d[i]=min(d[i],d[i-x]+1)\n return d[a] if d[a]<10**9 else -1",
 ["coin_change([1,2,5],11)==3","coin_change([2],3)==-1","coin_change([1],0)==0","coin_change([1,3,4],6)==2"]),
("topo","topo_order(n, edges): nodes 0..n-1, edge [a,b] means a before b. Return the lexicographically smallest valid order, or [] if there is a cycle.",
 "import heapq\ndef topo_order(n,e):\n g=[[] for _ in range(n)];d=[0]*n\n for a,b in e:g[a].append(b);d[b]+=1\n h=[i for i in range(n) if not d[i]];heapq.heapify(h);o=[]\n while h:\n  x=heapq.heappop(h);o.append(x)\n  for y in g[x]:\n   d[y]-=1\n   if not d[y]:heapq.heappush(h,y)\n return o if len(o)==n else []",
 ["topo_order(4,[[1,0],[2,0],[3,1]])==[2,3,1,0]","topo_order(2,[[0,1],[1,0]])==[]","topo_order(3,[])==[0,1,2]","topo_order(4,[[3,0]])==[1,2,3,0]"]),
("calc","evaluate(expr): evaluate an arithmetic string with non-negative integers, + - * /, parentheses and spaces. Division truncates toward zero. Do not use eval.",
 "def evaluate(s):\n t=[];i=0\n while i<len(s):\n  c=s[i]\n  if c.isdigit():\n   j=i\n   while j<len(s) and s[j].isdigit():j+=1\n   t.append(int(s[i:j]));i=j;continue\n  if c!=' ':t.append(c)\n  i+=1\n p=0\n def peek():return t[p] if p<len(t) else None\n def nxt():\n  nonlocal p\n  p+=1;return t[p-1]\n def atom():\n  x=nxt()\n  if x=='(':\n   v=ex();nxt();return v\n  if x=='-':return -atom()\n  return x\n def term():\n  v=atom()\n  while peek() in ('*','/'):\n   o=nxt();w=atom();v=v*w if o=='*' else int(v/w)\n  return v\n def ex():\n  v=term()\n  while peek() in ('+','-'):\n   o=nxt();w=term();v=v+w if o=='+' else v-w\n  return v\n return ex()",
 ["evaluate('1 + 2 * 3')==7","evaluate('(2+3)*(4-1)')==15","evaluate('14/3*2')==8","evaluate('(1-8)/2')==-3","evaluate('100')==100","evaluate('2*(3+(4*5))-6/4')==45"]),
("anagram","group_anagrams(words): group anagrams; sort words inside each group and sort the groups by their first word.",
 "def group_anagrams(w):\n d={}\n for x in w:d.setdefault(''.join(sorted(x)),[]).append(x)\n return sorted(sorted(g) for g in d.values())",
 ["group_anagrams(['eat','tea','tan','ate','nat','bat'])==[['ate','eat','tea'],['bat'],['nat','tan']]","group_anagrams([])==[]","group_anagrams(['a'])==[['a']]"]),
("spiral","spiral_order(m): return the elements of a rectangular matrix in clockwise spiral order.",
 "def spiral_order(m):\n o=[]\n while m:\n  o+=m[0];m=[list(r) for r in zip(*m[1:])][::-1]\n return o",
 ["spiral_order([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5]","spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]])==[1,2,3,4,8,12,11,10,9,5,6,7]","spiral_order([[1],[2]])==[1,2]","spiral_order([])==[]"]),
("lru","a class LRUCache(capacity) with get(key) (returns -1 if absent) and put(key, value); evict the least recently used key when full.",
 "class LRUCache:\n def __init__(s,c):s.c=c;s.d={}\n def get(s,k):\n  if k not in s.d:return -1\n  v=s.d.pop(k);s.d[k]=v;return v\n def put(s,k,v):\n  s.d.pop(k,None);s.d[k]=v\n  if len(s.d)>s.c:del s.d[next(iter(s.d))]",
 ["(lambda c:[c.put(1,1),c.put(2,2),c.get(1),c.put(3,3),c.get(2),c.put(4,4),c.get(1),c.get(3),c.get(4)])(LRUCache(2))==[None,None,1,None,-1,None,-1,3,4]","(lambda c:[c.put(1,1),c.put(1,2),c.get(1)])(LRUCache(1))==[None,None,2]"]),
("islands","num_islands(grid): grid is a list of strings of '1' (land) and '0'; count 4-connected islands.",
 "def num_islands(g):\n s=set((i,j) for i,r in enumerate(g) for j,c in enumerate(r) if c=='1');n=0\n while s:\n  n+=1;st=[s.pop()]\n  while st:\n   i,j=st.pop()\n   for q in ((i+1,j),(i-1,j),(i,j+1),(i,j-1)):\n    if q in s:s.remove(q);st.append(q)\n return n",
 ["num_islands(['11000','11000','00100','00011'])==3","num_islands(['0'])==0","num_islands([])==0","num_islands(['101','010','101'])==5"]),
("dijkstra","shortest_path(n, edges, s, t): undirected weighted edges [u,v,w]; return the minimal total weight from s to t, or -1.",
 "import heapq\ndef shortest_path(n,e,s,t):\n g=[[] for _ in range(n)]\n for u,v,w in e:g[u].append((v,w));g[v].append((u,w))\n h=[(0,s)];seen=set()\n while h:\n  d,x=heapq.heappop(h)\n  if x==t:return d\n  if x in seen:continue\n  seen.add(x)\n  for y,w in g[x]:heapq.heappush(h,(d+w,y))\n return -1",
 ["shortest_path(4,[[0,1,4],[0,2,1],[2,1,2],[1,3,5]],0,3)==8","shortest_path(3,[[0,1,1]],0,2)==-1","shortest_path(1,[],0,0)==0"]),
("rle","rle_decode(s): decode strings like '3[a2[c]]' to 'accaccacc' (count[substring], may be nested, counts can have several digits).",
 "def rle_decode(s):\n st=[];cur='';n=0\n for c in s:\n  if c.isdigit():n=n*10+int(c)\n  elif c=='[':st.append((cur,n));cur='';n=0\n  elif c==']':p,k=st.pop();cur=p+cur*k\n  else:cur+=c\n return cur",
 ["rle_decode('3[a2[c]]')=='accaccacc'","rle_decode('3[a]2[bc]')=='aaabcbc'","rle_decode('10[x]')=='x'*10","rle_decode('ab')=='ab'"]),
("semver","compare_versions(a, b): compare dotted numeric versions; return -1, 0 or 1. Missing parts count as 0.",
 "def compare_versions(a,b):\n x=[int(i) for i in a.split('.')];y=[int(i) for i in b.split('.')];n=max(len(x),len(y));x+=[0]*(n-len(x));y+=[0]*(n-len(y))\n return (x>y)-(x<y)",
 ["compare_versions('1.2','1.10')==-1","compare_versions('1.0.0','1')==0","compare_versions('2.01','2.1.0')==0","compare_versions('3.1','3.0.9')==1"]),
("primes","primes_below(n): list all primes strictly smaller than n.",
 "def primes_below(n):\n return [p for p in range(2,n) if all(p%d for d in range(2,int(p**.5)+1))]",
 ["primes_below(20)==[2,3,5,7,11,13,17,19]","primes_below(2)==[]","len(primes_below(10000))==1229"]),
("lis","lis_length(nums): length of the longest strictly increasing subsequence.",
 "import bisect\ndef lis_length(a):\n t=[]\n for x in a:\n  i=bisect.bisect_left(t,x);t[i:i+1]=[x]\n return len(t)",
 ["lis_length([10,9,2,5,3,7,101,18])==4","lis_length([7,7,7])==1","lis_length([])==0","lis_length([0,1,0,3,2,3])==4"]),
("window","min_window(s, t): shortest substring of s containing all characters of t with multiplicity, or '' if none.",
 "def min_window(s,t):\n from collections import Counter\n need=Counter(t);best=''\n for i in range(len(s)):\n  for j in range(i+1,len(s)+1):\n   if not need-Counter(s[i:j]):\n    if not best or j-i<len(best):best=s[i:j]\n    break\n return best",
 ["min_window('ADOBECODEBANC','ABC')=='BANC'","min_window('a','aa')==''","min_window('aab','aa')=='aa'"]),
("trap","trap_water(h): amount of rain water trapped between bars of heights h.",
 "def trap_water(h):\n return sum(max(0,min(max(h[:i+1]),max(h[i:]))-x) for i,x in enumerate(h))",
 ["trap_water([0,1,0,2,1,0,1,3,2,1,2,1])==6","trap_water([4,2,0,3,2,5])==9","trap_water([])==0","trap_water([3,3])==0"]),
("duration","parse_duration(s): parse strings like '1h30m', '45s', '2d3h' into total seconds. Raise ValueError for invalid input.",
 "import re\ndef parse_duration(s):\n if not re.fullmatch(r'(\\d+[dhms])+',s):raise ValueError\n return sum(int(n)*dict(d=86400,h=3600,m=60,s=1)[u] for n,u in re.findall(r'(\\d+)([dhms])',s))",
 ["parse_duration('1h30m')==5400","parse_duration('45s')==45","parse_duration('2d3h')==183600","__raises(parse_duration,'abc')","__raises(parse_duration,'')","__raises(parse_duration,'5x')"]),
("matrix_rot","rotate90(m): return a new square matrix equal to m rotated 90 degrees clockwise.",
 "def rotate90(m):return [list(r) for r in zip(*m[::-1])]",
 ["rotate90([[1,2],[3,4]])==[[3,1],[4,2]]","rotate90([[1,2,3],[4,5,6],[7,8,9]])==[[7,4,1],[8,5,2],[9,6,3]]","rotate90([[1]])==[[1]]"]),
("bank","transfer_all(balances, transfers): balances is a dict name->int, transfers a list of (src,dst,amount). Apply them in order, skip any with insufficient funds, unknown account or amount<=0, and return the new dict without modifying the input.",
 "def transfer_all(b,t):\n b=dict(b)\n for s,d,a in t:\n  if s in b and d in b and a>0 and b[s]>=a:b[s]-=a;b[d]+=a\n return b",
 ["transfer_all({'a':10,'b':0},[('a','b',5),('a','b',50),('b','a',1)])=={'a':6,'b':4}","transfer_all({'a':1},[('a','z',1)])=={'a':1}","transfer_all({'a':5,'b':5},[('a','b',-3)])=={'a':5,'b':5}","(lambda d:(transfer_all(d,[('a','b',1)]),d)[1])({'a':1,'b':0})=={'a':1,'b':0}"]),
("permut","next_permutation(nums): return the next lexicographic permutation as a new list (the smallest if nums is the largest).",
 "def next_permutation(n):\n a=list(n);i=len(a)-2\n while i>=0 and a[i]>=a[i+1]:i-=1\n if i>=0:\n  j=len(a)-1\n  while a[j]<=a[i]:j-=1\n  a[i],a[j]=a[j],a[i]\n a[i+1:]=a[i+1:][::-1]\n return a",
 ["next_permutation([1,2,3])==[1,3,2]","next_permutation([3,2,1])==[1,2,3]","next_permutation([1,1,5])==[1,5,1]","next_permutation([1,3,2])==[2,1,3]"]),
]
for name, desc, ref, tests in CODE:
    add("code", name, f"Write a Python function or class as specified. Reply with one ```python code block only.\n\nImplement {desc}",
        "code", 800, ref=ref, tests=tests)

BUGS = [
("median","def median(a):\n    a.sort()\n    return a[len(a)//2]","median(a) must return the median (mean of the two middle values for even length) and must not modify the input.",
 "def median(a):\n b=sorted(a);n=len(b);return (b[(n-1)//2]+b[n//2])/2",["median([3,1,2])==2","median([4,1,3,2])==2.5","(lambda x:(median(x),x)[1])([2,1])==[2,1]"]),
("bsearch","def search(a, x):\n    lo, hi = 0, len(a)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if a[mid] < x:\n            lo = mid\n        else:\n            hi = mid\n    return lo if a[lo] == x else -1","search(a,x) must return the index of the first occurrence of x in the sorted list a, or -1.",
 "import bisect\ndef search(a,x):\n i=bisect.bisect_left(a,x);return i if i<len(a) and a[i]==x else -1",["search([1,2,2,3],2)==1","search([1,3,5],5)==2","search([],1)==-1","search([1,3],4)==-1","search([1,3,5],0)==-1"]),
("flatten","def flatten(x, out=[]):\n    for i in x:\n        if type(i) == list:\n            flatten(i)\n        out.append(i)\n    return out","flatten(x) must return a flat list of all non-list elements of arbitrarily nested lists.",
 "def flatten(x):\n o=[]\n for i in x:o+=flatten(i) if isinstance(i,list) else [i]\n return o",["flatten([1,[2,[3]],4])==[1,2,3,4]","flatten([[5]])==[5]","flatten([])==[]","flatten([1])==[1]"]),
("leap","def is_leap(y):\n    return y % 4 == 0 and y % 100 != 0","is_leap(y) must follow the Gregorian calendar.",
 "def is_leap(y):return y%4==0 and (y%100!=0 or y%400==0)",["is_leap(2000) is True","is_leap(1900) is False","is_leap(2024) is True","is_leap(2026) is False"]),
("window_sum","def max_window(a, k):\n    s = sum(a[:k])\n    best = 0\n    for i in range(k, len(a)):\n        s += a[i] - a[i-k+1]\n        best = max(best, s)\n    return best","max_window(a,k) must return the maximum sum of k consecutive elements (values may be negative; 1<=k<=len(a)).",
 "def max_window(a,k):return max(sum(a[i:i+k]) for i in range(len(a)-k+1))",["max_window([1,2,3,4],2)==7","max_window([-5,-2,-3],1)==-2","max_window([4,-1,2,1],4)==6","max_window([9,0,0,0],2)==9"]),
]
for name, bad, spec, ref, tests in BUGS:
    add("code", "fix_" + name, f"This Python function is buggy. {spec}\n\n```python\n{bad}\n```\nReply with the corrected function in one ```python code block only.",
        "code", 600, ref=ref, tests=tests)

# ---------------------------------------------------------------- math (answers computed here)
R = random.Random(20261208)
ASK = "\n\nSolve step by step; round to 2 decimals if needed. End with a final line of exactly the form 'ANSWER: <number>'."
def m(prompt, ans): add("math", str(len([t for t in TASKS if t['cat']=='math'])), prompt + ASK, "num", 700, ans=ans)
for _ in range(5):
    p, q, d = R.randrange(12, 90), R.randrange(3, 12), R.choice([10, 15, 20, 25])
    m(f"A shop buys {p*q} notebooks in boxes of {q}. Each box costs {q*3} euros. The shop sells each notebook for 5 euros, but gives a {d}% discount on all of them. What is the profit in euros?", p*q*5*(100-d)/100 - p*q*3)
for _ in range(5):
    v1, v2, h = R.randrange(60, 100, 5), R.randrange(100, 140, 5), R.choice([1, 2, 3])
    gap = v1*h; m(f"Train A leaves a station at {v1} km/h. {h} hour(s) later train B leaves the same station in the same direction at {v2} km/h. How many minutes after train B leaves does it catch up with train A?", gap/(v2-v1)*60)
for _ in range(5):
    n, k = R.randrange(6, 11), R.randrange(2, 5)
    from math import comb
    m(f"A committee of {k+1} people is chosen from {n} people, and then one member of the committee is named chair. In how many different ways can this be done?", comb(n, k+1)*(k+1))
for _ in range(5):
    a, b, c = R.randrange(3, 20), R.randrange(2, 15), R.randrange(100, 400)
    N = R.randrange(500, 3000)
    m(f"How many integers from 1 to {N} are divisible by {a} or by {b+a} but not by both?", sum((i % a == 0) != (i % (a+b) == 0) for i in range(1, N+1)))
for _ in range(5):
    P, r, y = R.randrange(1, 20)*500, R.choice([2, 3, 4, 5, 6]), R.choice([2, 3, 4])
    m(f"{P} euros is put in an account with {r}% interest per year, compounded yearly. After the first year 200 euros is withdrawn (after interest is added). What is the balance after {y} years in total? Round to 2 decimals.",
      round((P*(1+r/100)-200)*(1+r/100)**(y-1), 2))
for _ in range(5):
    x, y_ = R.randrange(7, 40), R.randrange(3, 25); A, B = R.randrange(2, 7), R.randrange(7, 12)
    m(f"Adult tickets cost {B} euros and child tickets {A} euros. A total of {x+y_} tickets were sold for {x*B+y_*A} euros. How many adult tickets were sold?", x)
for _ in range(5):
    base, e, mod = R.randrange(3, 13), R.randrange(50, 300), R.choice([7, 11, 13, 17, 100])
    m(f"What is the remainder when {base}^{e} is divided by {mod}?", pow(base, e, mod))
for _ in range(5):
    a, b = R.randrange(8, 30), R.randrange(31, 60)
    from math import gcd
    m(f"Two lights blink every {a} seconds and every {b} seconds. They blink together at time 0. How many times do they blink together during the next 24 hours (not counting time 0)?", 86400 // (a*b//gcd(a, b)))

# ---------------------------------------------------------------- knowledge / logic
ASKA = "\n\nEnd with a final line of exactly the form 'ANSWER: <short answer>'."
KNOW = [
("What is the chemical symbol for tungsten?",["w"]),
("In which year did the Berlin Wall fall?",["1989"]),
("What is the capital of Australia?",["canberra"]),
("Which planet has the most mass in our solar system?",["jupiter"]),
("Who wrote the novel 'One Hundred Years of Solitude'? Give the surname.",["marquez","márquez"]),
("What is the time complexity of binary search on a sorted array of n elements, in big-O notation?",["o(logn)","o(log2n)","o(lgn)"]),
("Which HTTP status code means 'Too Many Requests'?",["429"]),
("What is the SI unit of electrical capacitance?",["farad"]),
("Which organelle produces most of a cell's ATP?",["mitochondri"]),
("In which year did the Dutch East India Company (VOC) get founded?",["1602"]),
("What is the longest bone in the human body?",["femur","thigh"]),
("Which git command applies the changes of one specific commit onto the current branch? Give the subcommand name only.",["cherry-pick","cherrypick"]),
("All bloops are razzies. All razzies are lazzies. Are all bloops necessarily lazzies? Answer yes or no.",["yes"]),
("Some cats are black. All black things absorb light. Can we conclude that some cats absorb light? Answer yes or no.",["yes"]),
("If all squares are rectangles and some rectangles are red, can we conclude that some squares are red? Answer yes or no.",["no"]),
("Anna is taller than Ben. Carl is shorter than Ben. Dora is taller than Anna. Who is the second tallest? Give the name.",["anna"]),
("A farmer has 17 sheep and all but 9 die. How many are left?",["9","nine"]),
("It takes 5 machines 5 minutes to make 5 widgets. How many minutes do 100 machines need for 100 widgets?",["5","five"]),
("A bat and a ball cost 1.10 euro. The bat costs 1.00 euro more than the ball. How many cents does the ball cost?",["5","five","5cents"]),
("If today is Wednesday, what day of the week is it 100 days from now?",["friday"]),
("Five people each shake hands once with every other person. How many handshakes happen?",["10","ten"]),
("What comes next in the sequence 2, 6, 12, 20, 30, ... ?",["42"]),
("I face north, turn right, turn right again, then turn left. Which direction do I face?",["east"]),
("How many times does the letter 'r' occur in the word 'strawberry'?",["3","three"]),
("Which is larger: 9.11 or 9.9?",["9.9"]),
("What is the next prime number after 89?",["97"]),
("Convert the binary number 101101 to decimal.",["45"]),
("What is hexadecimal FF plus hexadecimal 1, written in decimal?",["256"]),
("In Python, what does len(set('mississippi')) return?",["4"]),
("In Python, what is the value of [x*x for x in range(5)][-2]?",["9"]),
]
for i, (q, a) in enumerate(KNOW):
    add("knowledge", str(i), q + ASKA, "text", 400, ans=a)

NL = [
("Wat is de hoofdstad van de provincie Friesland?",["leeuwarden"]),
("In welk jaar was de Watersnoodramp in Zeeland?",["1953"]),
("Wie schilderde 'De Nachtwacht'?",["rembrandt"]),
("Wat is het meervoud van het woord 'museum'?",["musea","museums"]),
("Vul in met d, t of dt: 'Hij wor.. morgen veertig.' Geef het hele werkwoord.",["wordt"]),
("Vul het voltooid deelwoord van 'verhuizen' in: 'Wij zijn vorig jaar ... .'",["verhuisd"]),
("Welke rivier stroomt door Maastricht?",["maas"]),
("Hoeveel provincies heeft Nederland?",["12","twaalf"]),
("Een brood kost 2,40 euro. Ik koop er 3 en betaal met 10 euro. Hoeveel wisselgeld krijg ik in euro?",["2,80","2.80","€2,80","2,80euro"]),
("Piet is 3 keer zo oud als Jan. Samen zijn ze 48. Hoe oud is Jan?",["12","12jaar","twaalf"]),
("Wat betekent de uitdrukking 'de kat uit de boom kijken'? Kies A (eerst afwachten), B (een dier redden) of C (snel handelen). Antwoord met de letter.",["a"]),
("Wat is het tegenovergestelde van 'gierig'? Geef één woord.",["gul","vrijgevig","royaal"]),
("In welke maand wordt in Nederland Bevrijdingsdag gevierd?",["mei"]),
("Welk lidwoord hoort bij 'meisje': de of het?",["het"]),
("Een trein vertrekt om 14:47 en doet er 2 uur en 38 minuten over. Hoe laat komt hij aan?",["17:25","17.25","17u25"]),
("Wat is 15% van 240?",["36"]),
("Wat is het grootste Nederlandse Waddeneiland?",["texel"]),
("Hoeveel seconden zitten er in een kwart etmaal?",["21600","21.600","21600seconden"]),
("Wat is de verleden tijd (enkelvoud) van 'lopen'?",["liep"]),
("Als morgen maandag is, welke dag was het dan eergisteren?",["vrijdag"]),
]
for i, (q, a) in enumerate(NL):
    add("dutch", str(i), q + "\n\nSluit af met een laatste regel in precies deze vorm: 'ANSWER: <kort antwoord>'.", "text", 400, ans=a)

# ---------------------------------------------------------------- instruction following
def fmt(i, prompt, check): add("format", str(i), prompt, "py", 300, check=check)
fmt(0,"Return only a JSON object (no other text, no code fence) with keys \"name\" (string), \"age\" (integer) and \"tags\" (array of exactly 3 strings) for a fictional person.",
 "d=json.loads(t); ok=set(d)=={'name','age','tags'} and type(d['age'])is int and len(d['tags'])==3 and all(isinstance(x,str) for x in d['tags'])")
fmt(1,"List exactly 5 fruits, one per line, no numbering, no bullets, no other text.", "L=[x for x in t.split('\\n') if x.strip()]; ok=len(L)==5 and not any(re.match(r'\\s*([-*•]|\\d)',x) for x in L)")
fmt(2,"Write one sentence about the sea that has exactly 8 words. Output only the sentence.", "ok=len(t.split())==8 and t.count('.')<=1")
fmt(3,"Answer with a single word in all capital letters: what color is a ripe banana?", "ok=t=='YELLOW' or t=='YELLOW.'")
fmt(4,"Write a short paragraph about trees without using the letter 'z', ending with the word 'forest.'", "ok='z' not in t.lower() and t.rstrip().endswith('forest.') and len(t.split())>10")
fmt(5,"Return a CSV with header 'city,country' followed by exactly 3 rows of European capitals. Output only the CSV.", "L=[x for x in t.split('\\n') if x.strip()]; ok=len(L)==4 and L[0].strip()=='city,country' and all(x.count(',')==1 for x in L[1:])")
fmt(6,"Count from 10 down to 1, separated by commas and spaces, on one line, nothing else.", "ok=t=='10, 9, 8, 7, 6, 5, 4, 3, 2, 1'")
fmt(7,"Return only a JSON array with the first 6 square numbers.", "ok=json.loads(t)==[1,4,9,16,25,36]")
fmt(8,"Write exactly three bullet points (starting with '- ') about sleep. No title, no closing text.", "L=[x for x in t.split('\\n') if x.strip()]; ok=len(L)==3 and all(x.startswith('- ') for x in L)")
fmt(9,"Repeat this exact string and nothing else: Qx7!pL_9#aa", "ok=t=='Qx7!pL_9#aa'")
fmt(10,"Give a markdown table with columns Language and Year with exactly 4 programming languages. Only the table.", "L=[x for x in t.split('\\n') if x.strip()]; ok=len(L)==6 and all(x.strip().startswith('|') for x in L) and 'Language' in L[0] and 'Year' in L[0]")
fmt(11,"Answer only 'yes' or 'no' in lowercase: is 91 a prime number?", "ok=t.rstrip('.')=='no'")
fmt(12,"Schrijf precies twee zinnen in het Nederlands over fietsen. Geen andere tekst.", "ok=len(re.findall(r'[.!?](?:\\s|$)',t))==2 and ('fiets' in t.lower())")
fmt(13,"Return only a JSON object mapping each of the words apple, kiwi, banana to its length.", "ok=json.loads(t)=={'apple':5,'kiwi':4,'banana':6}")
fmt(14,"Sort these words alphabetically and output them on one line separated by '|': pear, apple, mango, fig", "ok=t.replace(' ','')=='apple|fig|mango|pear'")

# ---------------------------------------------------------------- SQL (executed on sqlite)
SCHEMA = """CREATE TABLE customer(id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, ordered DATE, status TEXT);
CREATE TABLE item(order_id INTEGER, product TEXT, qty INTEGER, price REAL);"""
def db():
    r = random.Random(7); c = sqlite3.connect(":memory:"); c.executescript(SCHEMA)
    cities = ["Utrecht", "Delft", "Gouda", "Breda"]
    for i, n in enumerate(["Ada","Bo","Cas","Dee","Eli","Fay","Gus","Hal","Ivy","Jan"], 1):
        c.execute("INSERT INTO customer VALUES(?,?,?)", (i, n, cities[i % 4]))
    for o in range(1, 41):
        c.execute("INSERT INTO orders VALUES(?,?,?,?)", (o, r.randrange(1, 10), f"2026-{r.randrange(1,13):02d}-{r.randrange(1,28):02d}", r.choice(["paid","paid","open","cancelled"])))
        for _ in range(r.randrange(1, 4)):
            c.execute("INSERT INTO item VALUES(?,?,?,?)", (o, r.choice(["pen","ink","pad","bag","lamp"]), r.randrange(1, 6), r.choice([1.5, 4.0, 7.25, 12.0, 30.0])))
    return c
SQL = [
("Number of customers per city: columns city, count; sorted by city.","SELECT city,COUNT(*) FROM customer GROUP BY city ORDER BY city"),
("Names of customers who have never placed an order, sorted by name.","SELECT name FROM customer WHERE id NOT IN (SELECT customer_id FROM orders) ORDER BY name"),
("Total revenue (qty*price) of all paid orders, one number.","SELECT SUM(qty*price) FROM item JOIN orders o ON o.id=order_id WHERE status='paid'"),
("The 3 products with the highest total quantity sold over all non-cancelled orders: columns product, total quantity; highest first, ties by product name.","SELECT product,SUM(qty) s FROM item JOIN orders o ON o.id=order_id WHERE status<>'cancelled' GROUP BY product ORDER BY s DESC,product LIMIT 3"),
("For each customer with at least 3 orders: name and number of orders, sorted by number of orders descending then name.","SELECT name,COUNT(*) n FROM customer c JOIN orders o ON o.customer_id=c.id GROUP BY c.id HAVING n>=3 ORDER BY n DESC,name"),
("Id of the order with the largest total value (qty*price summed), one number.","SELECT order_id FROM item GROUP BY order_id ORDER BY SUM(qty*price) DESC,order_id LIMIT 1"),
("Number of orders per month in 2026: columns month as two-digit text, count; sorted by month; only months with orders.","SELECT substr(ordered,6,2) m,COUNT(*) FROM orders GROUP BY m ORDER BY m"),
("Customer name and total paid revenue, only the single customer with the most paid revenue.","SELECT name,SUM(qty*price) s FROM customer c JOIN orders o ON o.customer_id=c.id JOIN item i ON i.order_id=o.id WHERE status='paid' GROUP BY c.id ORDER BY s DESC LIMIT 1"),
("Products that never appear in a cancelled order, sorted by name.","SELECT DISTINCT product FROM item WHERE product NOT IN (SELECT product FROM item JOIN orders o ON o.id=order_id WHERE status='cancelled') ORDER BY product"),
("Average number of items rows per order, rounded to 2 decimals, one number.","SELECT ROUND(AVG(n),2) FROM (SELECT COUNT(*) n FROM item GROUP BY order_id)"),
("For each city: city and total paid revenue (0 if none), sorted by city.","SELECT c.city,COALESCE(SUM(CASE WHEN o.status='paid' THEN i.qty*i.price END),0) FROM customer c LEFT JOIN orders o ON o.customer_id=c.id LEFT JOIN item i ON i.order_id=o.id GROUP BY c.city ORDER BY c.city"),
("Names of customers who have both a paid and an open order, sorted by name.","SELECT name FROM customer WHERE id IN (SELECT customer_id FROM orders WHERE status='paid') AND id IN (SELECT customer_id FROM orders WHERE status='open') ORDER BY name"),
]
for i, (q, ref) in enumerate(SQL):
    add("sql", str(i), f"SQLite schema:\n{SCHEMA}\nstatus is one of 'paid', 'open', 'cancelled'.\n\nWrite one query. {q} Select exactly the columns described, in that order.\nReply with one ```sql code block only.",
        "sql", 400, ref=ref)

# ---------------------------------------------------------------- long-context retrieval / reasoning
def doc(seed, n=60):
    r = random.Random(seed); rows = []
    owners = ["Sanne","Tom","Noor","Daan","Lotte","Bram","Eva","Sem"]
    for i in range(n):
        rows.append(dict(code=f"PRJ-{1000+i*7}", owner=r.choice(owners), budget=r.randrange(5, 90)*1000, state=r.choice(["active","paused","done"]), week=r.randrange(1, 53)))
    text = "\n".join(f"Project {x['code']} is led by {x['owner']}. Its budget is {x['budget']} euros, it is currently {x['state']} and it started in week {x['week']}." for x in rows)
    return rows, text
for i in range(15):
    rows, text = doc(100 + i); r = random.Random(500 + i); kind = i % 3
    if kind == 0:
        x = r.choice(rows); q, a = f"What is the budget in euros of project {x['code']}?", x["budget"]
    elif kind == 1:
        o = r.choice(rows)["owner"]; q, a = f"How many projects led by {o} are currently paused?", sum(y["owner"] == o and y["state"] == "paused" for y in rows)
    else:
        mx = max((y for y in rows if y["state"] == "active"), key=lambda y: y["budget"])
        if sum(y["state"] == "active" and y["budget"] == mx["budget"] for y in rows) > 1:
            mx = None
        x = r.choice(rows); y = r.choice(rows)
        q, a = (f"What is the sum of the budgets in euros of projects {x['code']} and {y['code']}?", x["budget"] + y["budget"])
    add("longctx", str(i), text + "\n\n" + q + ASK, "num", 600, ans=a)
