"""Compare the local token lookup to a separate exhaustive reference."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

SOURCE=r'''
#include <cassert>
#include <random>
#include "lookup.h"
int main(){
    std::mt19937 rng(1011);
    PromptLookup h;
    int repeated[]={3,4,5,6,7,8,3,4,5,6};
    h.min_match=5;
    h.begin(repeated,10,0);
    int out[8]={};
    assert(h.extend(7,out,3)==3 && out[0]==8 && out[1]==3 && out[2]==4);
    h.record(3,1);
    assert(h.hits==1 && h.offered==3 && h.calls==1 && h.extend(7,out,3)==0);
    try{h.record(2,3);return 1;}catch(const std::logic_error&){}
    h.begin(repeated,3,6);
    assert(h.ids.size()==9 && h.ids[6]==3 && h.hits+h.offered+h.calls==0);
    h.begin(repeated,4,0);
    assert(h.extend(7,out,6)==0);
    try{h.begin(repeated,1,7);return 1;}catch(const std::logic_error&){}
    // A direct lookup is valid only when *all* the best continuations agree.
    // Search by length first, without the running-best shortcut.
    for(int i=0;i<3000;++i){
        int n=30+rng()%112,cap=rng()%8,vocab=1+rng()%10;
        std::vector<int> ids(n);
        for(int &v:ids)v=rng()%vocab;
        if(i%3){
            int len=12+rng()%std::min(57,n/2-11);
            std::copy_n(ids.data(),len,ids.data()+n-len);
        }
        h.begin(ids.data(),n,0);
        int index=-1;
        if(cap>=2){
            for(int len=std::min(64,n-cap);len>=16 && index==-1;--len){
                for(int j=len;j+cap<=n;++j){
                    if(!std::equal(ids.end()-len,ids.end(),ids.begin()+j-len))continue;
                    if(index>=0 && !std::equal(ids.begin()+index,ids.begin()+index+cap,ids.begin()+j)){
                        index=-2;break;
                    }
                    index=j;
                }
            }
        }
        std::fill(out,out+8,-1);
        int used=h.continuation(out,cap);
        assert(used==(index<0?0:cap) && out[used]==-1);
        if(used){
            assert(std::equal(out,out+used,ids.begin()+index));
            h.record(used,used-1,true);
            assert(h.continuation(out,cap)==0);
            assert(h.direct_calls==1 && h.direct_offered==used && h.direct_hits==used-1);
            h.begin(ids.data(),n,0);
            assert(h.direct_calls+h.direct_offered+h.direct_hits==0 && h.continuation(out,cap)==cap);
        }
    }
    std::vector<int> tied;
    for(int t=0;t<3;++t){
        for(int i=1;i<=21;++i)tied.push_back(i);
        if(t<2){tied.push_back(30);tied.push_back(31+t);}
    }
    h.begin(tied.data(),tied.size(),0);
    assert(h.continuation(out,2)==0);
    tied[45]=31;
    h.begin(tied.data(),tied.size(),0);
    assert(h.continuation(out,2)==2 && out[0]==30 && out[1]==31);
    for(int i=0;i<5000;++i){
        int n=1+rng()%256,cap=rng()%7,vocab=1+rng()%9;
        std::vector<int> ids(n);
        for(auto &t:ids)t=rng()%vocab;
        h.begin(ids.data(),n,0);
        int first=rng()%vocab;
        std::fill(out,out+8,-1);
        int used=h.extend(first,out,cap);
        int want=0,base=-1;
        auto combined=ids;
        combined.push_back(first);
        for(int len=std::min(32,n-1);len>=5 && base<0;--len){
            for(int j=n-1;j>=len;--j){
                if(std::equal(combined.end()-len,combined.end(),ids.begin()+j-len)){
                    base=j;want=std::min(n-j,cap);break;
                }
            }
        }
        assert(used==want && out[want]==-1);
        if(want)assert(std::equal(out,out+want,ids.begin()+base));
    }
}
'''


class Lookup(unittest.TestCase):
    def test_exhaustive(self):
        with TemporaryDirectory() as tmp:
            binary=Path(tmp)/'check'
            subprocess.run(['g++','-Wall','-Wextra','-O2','-std=c++17','-I',Path(__file__).parent,
                            '-x','c++','-','-o',binary],input=SOURCE,text=True,check=True)
            subprocess.run([binary],check=True)
