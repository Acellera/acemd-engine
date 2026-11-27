/*
MIT License

Copyright (c) 2017 Gabriel Altay

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Lookup generated using MIT-licensed galtay/hilbertcurve distance_from_point,
for a two-bit three-dimensional Hilbert ordering.
*/
#pragma once
__device__ __constant__ unsigned char kHilbertOrder[64]={0,3,60,63,1,2,61,62,30,31,32,33,29,28,35,34,7,4,59,56,6,5,58,57,25,24,39,38,26,27,36,37,8,11,52,55,15,12,51,48,16,23,40,47,19,20,43,44,9,10,53,54,14,13,50,49,17,22,41,46,18,21,42,45};
