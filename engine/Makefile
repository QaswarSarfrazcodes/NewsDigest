# Linux / WSL / Colab:  make        (builds both engines)
CXX      = g++
MPICXX   = mpicxx
CXXFLAGS = -O2 -std=c++17 -Wall

all: newsdigest_serial newsdigest_parallel

newsdigest_serial: src/serial.cpp src/common.hpp
	$(CXX) $(CXXFLAGS) src/serial.cpp -o $@

newsdigest_parallel: src/parallel.cpp src/common.hpp
	$(MPICXX) $(CXXFLAGS) -fopenmp src/parallel.cpp -o $@

clean:
	rm -f newsdigest_serial newsdigest_parallel
