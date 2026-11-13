#pragma once

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <set>
#include <unordered_map>
#include <utility>

using std::string;
using std::vector;

string read_shi(const string filename, const int num_chars);
vector<int> encode_vocab(const string& str);
string decode_vocab(const vector<int>& arr);
std::pair<vector<int>, vector<int>> get_data(const string& str, const float div=0.9f);
