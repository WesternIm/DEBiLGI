b=$1;m=$2;k=$3;s=$4
[ $b = new ] && export DEBILGI_THOUGHT_TURN_SCOPE=1
cd /tmp/nap-src/$b; PYTHONPATH=src:. /tmp/v/bin/python /tmp/s/chat3.py /tmp/nap-src/$b $k 2 all72.txt $s > /tmp/s/ears-$b-$m-$k.txt 2>/tmp/s/ears-$b-$m-$k.err
