"""
parametre:
        y = a.x + b
llm eğitim aşamaları:
    pre-train
        milyon ham token metin ver
        yalnızca bir sonraki kelimeyi tahmin etmesini iste
        dil - bilgi - mantık öğrenimi bu aşamada
        burdan base-model olarak çıkar
            yalnızca metni devam ettirebilir, sohbet edemez, talimata uyamaz
    sft
    rlhf/dpo (tercih)
        model aynı soruya iki cevap
        insan ya da başka model hangisi daha iyi onu seçecek
        doğru cevap etiketi yok, a > b var (reinforcement learning)
finetuning
    sft: bu soruya bu şekilde cevap ver
        diye binlerce soru cevap örneği veriyosun
        model o tarzı öğreniyor. türkçesini geliştirmek için de
        türkçe örnekler kullanılabilir
    unsupervised: doğru cevap etiketi yok, model kendisi yapıyı bulur
    self-supervised: etiketi insan değil llm yazar
LoRa: ek eğitimi ucuza yapmak. modelin milyar parametresini
    yeniden eğitmek yerine ek parçalar ekliyorsun ve yalnızca onları
    eğitiyorsun.
unsloth/bartowski: modeli ggufye çeviriyor
    unsloth: fine tuning hızlı ve az kaynaklı
    bartowski: yeni çıkan modelleri hızlıca ggufye çeviren adam
f = lambda s: s === def f(s):\n\treturn s    
"""