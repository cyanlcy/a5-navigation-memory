"""Declarative pair scoring on public visual descriptors and motion history only."""
from itertools import combinations

# All parameters are visible to both optimizer arms. No recipe uses room metadata.
RECIPES = {
    "A": (2,0,0,0,0), "B": (0,2,0,0,0), "C": (1,2,0,0,0),
    "D": (2,1,0,0,0), "E": (3,1,0,1,0), "F": (3,1,0,-1,0),
    "G": (2,0,1,0,0), "H": (1,1,1,0,0), "I": (1,2,1,0,0),
    "J": (1,1,0,1,0), "K": (1,2,0,1,0), "L": (1,1,0,-1,0),
    "M": (1,2,0,-1,0), "N": (2,1,1,1,0), "O": (2,1,1,-1,0),
    "P": (1,1,1,0,1), "Q": (2,1,0,0,1), "R": (1,2,0,0,1),
    "S": (1,1,1,1,1), "T": (1,1,1,-1,1), "U": (2,0,1,0,1),
    "V": (0,2,1,1,0), "W": (0,2,1,-1,0), "X": (0,2,0,0,1),
}


def select(method, entries, visual_distance):
    n=len(entries)
    if method=="current": return []
    if method=="recent": return [n-2,n-1]
    if method=="both_sides":
        return sorted(next(i for i,v in enumerate(entries) if v["yaw"]==d and v["pitch"]==0) for d in [-90,90])
    if method=="clip":
        primary=max(range(n),key=lambda i:entries[i]["similarity"])
        others=[i for i in reversed(range(n)) if i!=primary]
        second=next((i for i in others if visual_distance[primary][i]>.05),
                    max(others,key=lambda i:visual_distance[primary][i]))
        return sorted((primary,second))
    weights=RECIPES[method]
    def score(pair):
        i,j=pair
        a,b=entries[i],entries[j]
        signals=((a['relevance']+b['relevance'])/2,
                 abs(a['yaw']-b['yaw'])/180,
                 visual_distance[i][j],(int(a['pitch']==0)+int(b['pitch']==0))/2,
                 (i+j)/(2*(n-1)))
        return sum(w*v for w,v in zip(weights,signals))
    return list(max(combinations(range(n),2),key=score))
