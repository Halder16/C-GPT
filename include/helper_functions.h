#pragma once

#include <vector>
#include <iostream>
#include <string>

using std::vector;
using std::cout;
using std::endl;
using std::string;

void print_vector(const auto& arr){
    for(auto ele: arr){
        cout<<ele<<" ";
    }
    cout<<endl;
}

void print_2d_vector(const auto& arr){
    for(auto ar:arr){
        for(auto el:ar){
            cout<<el<<" ";
        }
        cout<<endl;
    }
    cout<<endl;
}

inline void print_string(const string str){
    for(size_t i=0;i<str.size();i++){
        cout<<str[i];
    }
    cout<<endl;
}