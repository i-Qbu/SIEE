#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace e7 {
using namespace std;
using U=uint32_t;
using B=uint8_t;
using Key=uint64_t;
using Bytes=span<const B>;
constexpr int Batch=8192, DevN=32768, Pre=393216, End=524288;
constexpr size_t MiB=1u<<20;
constexpr double Price=1e-5;
inline void check(bool b,const string& msg){if(!b)throw runtime_error(msg);}
inline double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
inline Key mix(Key x){
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
inline Key digest(const void* p,size_t n){
    auto b=static_cast<const B*>(p);
    Key h=0xcbf29ce484222325ULL;
    for(size_t i=0;i<n;++i) h=(h^b[i])*1099511628211ULL;
    return h;
}
inline string resolve_arena_path(const string& rel){
    if(filesystem::exists("arena/"+rel)) return "arena/"+rel;
    if(filesystem::exists(rel)) return rel;
    if(filesystem::exists("../arena/"+rel)) return "../arena/"+rel;
    return "arena/"+rel;
}
struct Tape{
    vector<B> x,beg,lang;
    void size(size_t n){x.resize(n);beg.resize(n);lang.resize(n);}
    void add(const vector<B>& v){
        check(!v.empty(),"empty document");
        beg.resize(x.size()+v.size());beg[x.size()]=1;
        x.insert(x.end(),v.begin(),v.end());
    }
};
struct Deck{
    Tape train,eval[3];
    U first[3][DevN]{},common[3][DevN]{};
    void load(int id,int k){
        check(id>=101&&id<=104&&(k==0||k==1||k==2||k==4||k==8),"development only");
        string f=resolve_arena_path("inputs/"+to_string(id)+"_"+to_string(k)+".dat");
        ifstream in(f,ios::binary);
        in.exceptions(ios::badbit|ios::failbit);
        auto read=[&](void* a,size_t n){in.read(static_cast<char*>(a),n);};
        auto get=[&](Tape& t,size_t n){
            t.size(n);
            for(auto u:{&t.x,&t.beg,&t.lang}) read(u->data(),n);
            check(t.beg[0]&&*max_element(t.beg.begin(),t.beg.end())==1 &&
                  *max_element(t.lang.begin(),t.lang.end())<=2,"invalid metadata");
        };
        get(train,End);for(auto& t:eval)get(t,DevN);
        read(first,sizeof first);read(common,sizeof common);
        check(in.tellg()==streampos(filesystem::file_size(f))&&train.beg[Pre],"incomplete deck");
    }
};
enum class Mode{Full,Direct,Commit,Forward,Plain,Frozen};
enum class Intervention{None,Cut,Swap,NoTurn,NoSurface,NoPeer,Block,NoShare,NoBracket};
struct Config{
    string arm="SIEE";
    int seed=30,gpu=0,scale=0;
    double lr=0.0025,mult=1;
    Mode mode=Mode::Full;
};
struct Trace{
    // Per step charges. Credit may use feedback only after issuing the probability.
    double search{},hold{},protect{},reconstruct{},read{},credit{},future{};
    Key births{},reuse{},retire{},broken{},opens{},chain{},depth{};
    Key route{},parent{},path{},last{};
    int proposed{},tried{},back{},age{},peers{},flags{},repeat{},offered{-1};
    int bestDirect{-1},bestDeep{-1},winner{-1},birth{},ask{-1};
    double quote{},gain{},gain2{},variance{},alpha{},effort{},correction{},surface{},share{};
};
struct Memory{size_t persistent{},peak{};};
using Score=function<void(size_t,const double*,const Trace&)>;
struct Agent{
    virtual ~Agent()=default;
    virtual void save()=0;
    virtual void restore()=0;
    virtual void train(Bytes x,Bytes starts,Bytes tail,const Score& score)=0;
    virtual void eval(Bytes x,Bytes starts,const Score& score,
                      Intervention how=Intervention::None,Key cut=0)=0;
    virtual Key hash() const=0;
    virtual Memory memory() const=0;
    virtual void finish(){}
    virtual void sync(){}
    virtual Key replay() const{return 0;}
};
unique_ptr<Agent> make_cpu(const Config&);
unique_ptr<Agent> make_tf(const Config&);
void cuda_check_device(int);
inline unique_ptr<Agent> create(const Config& c){
    return c.arm.starts_with("TF")?make_tf(c):make_cpu(c);
}
inline double sq(double x){return x*x;}
inline double half(const double* p,int y){
    return 0.5*(1+inner_product(p,p+256,p,0.0))-p[y];
}
inline void proper(const double* p){
    double sum=0;
    for(int i=0;i<256;i++){
        if(!(p[i]>0&&p[i]<=1))throw runtime_error("invalid probability");
        sum+=p[i];
    }
    if(abs(sum-1)>1e-9)throw runtime_error("probability mass");
}
inline Key pred_hash(Key h,const double* p){
    return mix(h^digest(p,256*sizeof(double)));
}
struct File:ofstream {
    explicit File(string path){
        exceptions(failbit|badbit);
        check(!filesystem::exists(path),"no overwrite "+path);
        open(path);*this<<setprecision(17);
    }
};
}
