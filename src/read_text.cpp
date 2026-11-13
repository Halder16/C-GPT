#include "../include/read_text.h"

using std::vector;
using std::cout;
using std::endl;
using std::string;
using std::ifstream;
using std::set;
using std::cerr;
using std::unordered_map;
using std::pair;


unordered_map<char, int> stoi;
unordered_map<int, char> itos;


string read_shi(const string filename, const int num_chars){
    ifstream file(filename);

    //reading file
    if (!file.is_open()) {
        cerr<< "Failed to open file..."<<endl;
        return "";
    }

    string stuff(num_chars, '\0');

    file.read(stuff.data(), num_chars);
    stuff.resize(file.gcount());

    file.close();

    //building the mapping
    set<char> st;

    for(size_t i=0;i<stuff.size();i++){
        st.insert(stuff[i]);
    }

    vector<char> store(st.begin(), st.end());

    for(size_t i=0;i<store.size();i++){
        stoi[store[i]] = i;
        itos[i] = store[i];
    }

    return stuff;
}



vector<int> encode_vocab(const string& str){
    if(stoi.empty()){
        cerr<<"stoi mapping empty, cant encode..."<<endl;
        return {};
    }

    vector<int> res;
    for(size_t i=0;i<str.size();i++){
        res.push_back(stoi[str[i]]);
    }

    return res;
}



string decode_vocab(const vector<int>& arr){
    if(itos.empty()){
        cerr<<"itos empty, cant decode..."<<endl;
        return "";
    }

    string res;
    for(size_t i=0;i<arr.size();i++){
        res.push_back(itos[arr[i]]);
    }

    return res;
}



pair<vector<int>, vector<int>> get_data(const string& str, const float div){
    if(str.empty()){
        cerr<<"Input cant be empty."<<endl;
        return {};
    }

    if (div <= 0.0f || div >= 1.0f) {
        cerr<<"Split ratio must be between 0 and 1."<<endl;
        return {};
    }

    vector<int> encoded = encode_vocab(str);
    size_t n = encoded.size()*div;

    vector<int> train_data(encoded.begin(), encoded.begin()+n); // like this -> [start, end)
    vector<int> val_data(encoded.begin()+n, encoded.end());

    return {train_data, val_data};
}