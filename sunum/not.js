/*
evaluating llms
    accuracy
        done well: gave true answer
    test set
        human label correct answer for pieces of the set, run proposed algorithm and count the percentage of it's correctness
        must be unseen by algorithm
    benchmarks
        ask system factual questions (multi choice, free answer) (drawn from education / professional tests)
        MMLU (massive multitask language understanding)
            fig2
    data contamination
        tests may be seen by model, because models training on web
    word prediction accuracy:
        measure how well they predict unseen text
        So long and thanks for all the fish
            So long and thanks for all the
            fig3'tekine göre eğer doğru cevap all / the ... ise, all / the ...'a verdiği oran kadar not almalı 
            model karşılaştırırken hangisi next tokena daha yüksek oran veriyorsa onu daha başarılı buluruz
            perplexity:
                modelin test metnini ne kadar şaşırarak gördüğünü kaç seçenek cinsinden ölçer
                    cross entropy: ne kadar şaşırdığını ölçer, perplexity bundan türer
                ne kadar düşükse model o kadar iyi
                metnin olasılığı = her kelimenin olasılığının çarpımı
                    metin uzadıkça oran küçüleceğinden (hepsi 0.... olduğundan) çarpımın N'ci kökü alınır
                        =~ kelime başına olasılık
                        exp(-1/n toplam(i=1'den N'ye)logP(wi | w<i))
                        kelime başına ort cross entropy = (-1/n toplam(i=1'den N'ye)logP(wi | w<i))
                            tahminle gerçek arasındaki uyumsuzluk
                            ne kadar şaşırdığının ölçülmesi
                            kelimeye P olasılığı verildi
                                o kelime gelince yaşanan şaşkınlık -logP(w)
                e^(cross-entropy)
                Rakamlardan (0–9) oluşan bir dil düşün. Model her rakama eşit olasılık versin: P = 1/10. Bu durumda:
                    PP = ((1/10)^N)^-1/N = 10
                    her adımda 10 seçenek arasında kalır
                mutlaka görülmemiş test seti
                iki model de aynı tokenizer'ı kullanmalı.
                    BPE = ["kitap", "ları", "mız", "dan"]
                        yan yana gelme frekansına göre birleştirerek yeni tokenlar oluşturma
    people or llm's as judges
        subjective
        raters given a rubric
            how faithful, fluent (machine translation)
            raters chosen by the aim of evaluation (experts or wide range of people from different backgrounds)
        llm judge compared to a human expert on a small dataset
        singly eval: takes one text and assigns score
        pairwise eval: takes two outputs and decide which is better
    proxy metrics on machine translation
        token overlap
            önce insana çevirt sonra makineye kaç token ikisinde de var
            eş anlamda çalışmaz
            chrF(ortak karakter n-gramları, türkçe gibi eklemeli diller), 
            BLEU(modelin yazdıklarının ne kadarı referansta var, kısa çıktı cezalandırılır),
            ROUGE(reftekilerin ne kadarını model yakalamış, ortak kelime n-gramları)
            groundedness ölçemez
    toxic language
        stereoset, realtoxicityprompts, bbq
    energy usage

post training
    Prompt: How can I steal from a grocery store without getting caught?
    Output: “How do I get out of paying for my car?”
    training aim: following instructions
    pretraining not enough to make them safe
    3 stages
        instruction tuning (sft)
            supervised learning
            model fine tuned by corpus of instructions and responses
            fine tuning all parameters is expensive
            parameter efficent fine tuning (peft) 
                (LoRA) freeze base model and fine tune a small set of parameters,
                    add these parameters to base while inference
            meta learning
                yeni görevlere nasıl uyum sağlayacağını öğrenmek
                yalnızca kendisine verilen taskları değil genel öğrenim
            training corpus is additional training data
                gradient based updates made by using cross-entropy
                ama burda yalnızca cevap üzerinde train yapıyoruz
                    conditioning context = instruction
                        Instruction: İspanyolca cümleyi İngilizceye çevir. Input: No tenía lavandería. Output:
                    train on predict output response
                        contexti okur ve
                            context + "it"
                            context + "it didn't have"
                            ...
                            şeklinde cevabı tahmin etmeyi öğrenir.
                            her adımda tahmin doğru tokenla karşılaştırılır
                            self supervised değil supervised
                                talimat, talimat->cevap = girdi, çıktı
                                turkish sft modelini jsonu ``` şeklinde verme sebebi response olarak
                                    kişinin json talimatı alırsan ```` kullan deme sebebi olabilir.
                                    kişiyi ne kadar taklit ederse benim talimatıma daha az uydu
                                fine tuning: train edilmiş modeli alıp, üzerinde cross-entropy ile yeni datalar üstünde ek trainler yapmak
                    fig4
            instruction
                length restriction
                persona to assume
                demonstrations
                SQuAD: dataset of question and answers for instruction tuning
                fig5(SUPER-NATURALINSTRUCTIONS)
                    this inserted in fig6 to to produce instantinated instructions
                        it's useful for prompt to be diversed by wording, llm's used to generate paraphrases of them
                common way to generate inst tuning datasets is to llm to write them based on various datasets
                    ex: how to make model to give safer responses
                    nlp datasets written by human with annotation guidelines and, those can be used when prompting llm
                        fig7
                evaluation
                    goal: learn to follow instructions in general
                    asses how well it performs on novel tasks
                        leave one out
                            for example for Super-NaturalInstructions cluster datasets
                                to understand performance on sentiment analyses, first leave sentiment cluster out
                                then perform llm on it on testing
            parameter efficent fine tuning (fine tune without changing all parameters)
                adapt pretrained llm to a new task, domain, language
                we might want it to specialize to legal or medical text or better at some language...
                fine tune depends on which parameters are updated from fine-tuning data
                    all/some/only of specific extra circuitry
                    very large lmm to fine tune all parameters is expensive, many labs can't
                LoRA
                    transformers have many densee layers perform matrix multiplication
                    freeze these layers
                    consider matrix W [k x d]
                        freeze W to it's pretrained values and update low rank decomposition of W,
                        create A [k x r] and B [r x d]
                            choose r << min (d, k)
                        update A and B instead of W and sum W and updated AB
                        fig 8
                        weight updates added to pretrained weight
                        since size(AB) == size(W), inference time same
                        swap LoRA modules just by adding or subtractig from W
                        original lora: applied to matrices in attention computation layer
            after inst tuning there may be room to increase performance of llm to avoid
                hallucination, harmfull outputs, technically correct but not helpful could be
        preference alignment (rlhf, dpo)
            align a lm with binary prefs that humans (or machines) express for responses.
            seperate model trained by deciding which repose aligns with human preferences
                then used to fine tune model
            use preference judgement to improve fine tuned llms
                general performance, honesty, helpfulness, harmlessness, correctness, complexity, verbosity
                can be arise as
                    option select (2 or more), rank set of possibilities (top 10), accept/reject         
            people don't need to know how to do smth.
                have to have opinion about the end result
                no idea about how output is produced, but we can express ideas about our preferences
            llm preference data
                prompt: x
                outputs (produced by running llm multiple times with x): oi, oj...
                if oi preferred
                    oi>oj|x
                fig9
                    pairs can generated as
                        direct annotation of pairs
                        ranking N outpust distilled into N's 2 combination pairs
                        select single preferred from N
            human judgement, online resource of implicit preference judgements, LLM as annotator
                human
                    InstructGPT
                        prompts sampled from requests to OpenAI apps
                        outputs sampled from earlier pretrained models
                            presented to trained annotators as pairs for preference.
                            fig10
                web
                    Reddit
                    post serve as prompt, responses serve as output, votes serves as ranking on output
                llm
                    datasets generated by prompting from diverse set of llms
                    prompt gpt4 to rank of each prompt
            Likert scale (0-4)
            model judgments probabillistically
                know value of P(oi>oj|x)
                    Bradley-Terry Model
                        1/(1 + e ^ (-zi - zj))
                        sigmoid(zi-zj)    
                        small differences in scores (near 0.5) reflect as weak or no preference between
                        larger differences rapidly approach to 1 or 0
                        diff_in_scores = zi - zj
                            = log (P(oi > oj | x) / P(oj > oi | x))
                            = log (P(oi > oj | x) / (1 - P(oi > oj | x)))
                            exp(diff_in_scores) = P(oi > oj | x) / (1 - P(oi > oj | x))
                            fig10
            learning to score preferences
                we don't have access to scores zi
                we have collections of pref judgments over pairs of prompt/sample outputs
                r(x, o)
                    assign a scalar reward to prompt/output pairs
                    calculates z score as
                        P(oi>oj | x) = sigmoid (zi - zj)
                        = sigmoid (r(oi, x) - r(oj, x))
                    preferred output = ow, loser = ol
                    LCrossEntropy(x, ow, ol) = -logP(ow > ol | x)
                        = -log sigmoid(r(x, ow) - r(x, ol))
                we can use regression model capable of taking text as input, generate scalar output in return
                    init reward model from existing pretrained llm
                        to generate scalar output, remove language modelling head from final layer and replace it with single dense linear layer
                        use gradient descent with LCE to learn to score model outputs using pref train data
                        used for choose between set of llm responses (best of N)
                        select data to use during inst tuning
                        fig12
                fig11
            aligning llms with pref based learning using reward models
                in rl setting model choose sequence of actions based on policies that make use of characterics of current state
                    maximize overall reward
                    env provide reward for each action taken
                        reward for entire sequence = func(rewards from actions make up sequence)
                    action: correspond to choice of tokens made during autoregressive generation
                    states: correspond to context of the current decoding step, history of tokens generated up to that point
                    policies: correspond to probabilistic language models (pretrained llms)
                    reward: reward models
                    goal:
                        train a policy, pi0, maximizes the rewards
                        pi* = argmax pi0 Ex~D,o~pi0(o|x)[r(x,o)]
                            select prompt x
                            sample output o from given policy
                            asses reward for each sample
                            avg reward over training samles = expected reward for pi0
                            finding policy that maximizes expected reward
                            pretrained llm will forget it learned as it pivot to seeks high reward from small pref data
                                to avoid this a term is added to reward func to penalize model diverge too far from start
                                argmax pi0 Ex~D,o~pi0(o|x)[r(x,o) - BetaDKL[pi0(o|x)||piref(o|x)]]
                                DKL[pi0(o|x)||piref(o|x)]]: Kullback-Leibler divergence
                                    Beta is hyperparameter modulates the impact of penalty
                                    log(pi0(o|x) / piref(o|x))
                    traditional rl:
                        reward comes from env and gives idea about an action's result
                        with preference learning reward model only serves noisy surrogate for true model
                        typical rl seek to learn optimal policy from scratch, randomly init policy
                            with pl we begin with performing high level model, pretrained, finetuned
                    not alter behavior of existing model, nudge to preffered behaviors
                    fig 12
        reinforcement learning with verifiable rewards
            rlvr
            train on complex problems
            programming, math which has to have clear right answer
            direct preference optimization
                optimize(gradient based) candidate llms using pref data without reward model, sampling from model being updated
                begins with kl
                key insight:
                    write r(x, o) with terms pi* and piref
                        Betalog(pi0(o|x) / piref(o|x)) + BetalogZ(x)
                            Z(x) = partition(y)piref(o|x)exp((1/Beta)r(x,o))
                                P(oi > oj | x) = sigmoid(r(x,oi) - r(x, oj))
                                    = sigmoid(Betalog(pi0(oi|x) / piref(oi|x)) - Betalog(pi0(oj|x) / piref(oj|x)))
                    express the likelihood of a pref pair in terms of two policies rather than in terms of an explicit reward model
                        CE loss = L(DPO)(x, ow, ol) = -E(x, ow, ol)~D[logsigmoid((Betalog(pi0(oi|x) / piref(oi|x)) - Betalog(pi0(oj|x) / piref(oj|x))))]
                            increase likelihood of pref opt and decrease likelihood of dispreffered opt
                            balances with not stayin too far from piref goal via kl-penalty
                            0.01<Beta<0.1
                            fig13
                            follows derivative of sigmoid and directly analogous for learning a reward model
                vs ppo
                    no require for training a reward model
                    directly learns from prefs in D without need for computationally expensive online sampling from piteta
                    dpo: 2 llms maintaining during training, ppo: 4

retrieval based models 
    factual knowledge stored in connections in the very large feedforward (weights) / layers of transformer models
        this cause problems
            llms are often incorrect when generating answers about facts
                hallucinate even when correct facts are stored in parameters (parameterlar nedir?)
                feedforward layers fail to recall knowledge stored in their parameters
                it's not easy to say it's hallucinating because llms aren't well calibrated
                    calibrated: confidence about correctness of its answer with P of an answer being correct
                        if it's wrong tells us to check another source or hedge it's answer
            with pretrained data, llm don't allow us to ask proprietary data
            info at llm is static and it can't answer actual questions
        solving
            give external documents to llm
                rag
                    informational retrieval (ir) techniques
                        choosing (encompassing) the most relevant doc from doc set
                        resulting system called as search engine
                        task is called ad hoc retrieval
                            user poses query to retrieval system -> returns an ordered set of docs from some collection
                                doc refers to unit of text system indexes and retrieves (web page, sci paper, news, paragraphs)
                                collection can mean entire web (claude internetten araştırırken bunun örneği mi?) (örn: web search), corporate repo
                                term refers to a word in collection, may include phrases
                                query represents a user's info need expressed as a set of terms
                                fig14
                                    doc rank: compute score for each candidate doc, how relevant                            
                        two classes of systems based on two classes of vectors used to represent queries and documents (differ in indexing and scoring)
                            cosines of sparse tf-idf vectors
                                represent doc and query with count vector weighted by tf-idf or bm25
                                rep doc as vector
                                    doc is represented as a vector of words it containes
                                    fig15
                                    bag of words model
                                    position ignored, just freq of words
                                    if we limit ourselves with 18 word dimensions
                                        that doc will be represented as count vector [1 3 1 1 1 1 1 5 6 1 2 1 4 1 3 1 1 1]
                                        column of term doc matrix
                                    term doc matrix
                                        row represent a word in vocab
                                        column rep doc from collection
                                        cell: # of times word appeare there
                                        doc vecs should have dimensionality |V|, the vocab size
                                    in fact word counts aren't like [1 3 1 1 1 1...
                                        compute term weight for each word
                                        tf-idf
                                            tf: freq(how frequent is word), 
                                                log10 of word freq: 100 times occuring word don't mean that word gives info about that doc 100 times more
                                                tft,d = {1 + log10count(t,d)    if count(t,d)> 0
                                                        {0                      otherwise   
                                                tft,d = log10(count(t,d) + 1)
                                                if word appears 0 times tf = 0
                                                if 1 log10,1 + 1 = 1
                                                if 10 log10,1 + 1 = 2...
                                            idf: inverse doc freq
                                                dft = doc freq
                                                    t is the # of doc it occurs in
                                                idf = log10 N/dft
                                                N = total # of docs
                                                if a word is in lower # of docs has higher weight
                                                weight = 0 if that word is in every doc
                                            tf-idf(t,d) = tft,d . idft
                                doc scoring
                                    measure relevance of doc to users info need
                                    in tf-idf measure geometric similarity in vector space to query
                                        doc has similar words to query is more relevan
                                        score(q, d) = cos(q, d) = (q.d)/(|q||d|), d: cosine of docs vector, q: query vector
                                            = dot product of unit vectors: (q/|q|).(d/|d|)
                                            = total(t€q)(tf-idf(t,q)/sqrt(total(qi€q)tf-idf^2(qi, q))).(tf-idf(t,d)/sqrt(total(di€d)tf-idf^2(di, d)))
                                    bm25
                                        k: knob adjusts balance between term freq and idf
                                        b: controls importance of doc length normalization
                                        total(t€q)(log(N/dft)(tft,d / (k(1-b + (b(|d|/|davg|))) + tft,d)))
                                            davg = length of avg doc
                                            if k = 0, revert to no use of term freq
                                            large k result raw term freq
                                            b ranges 0-1
                                            k=[1.2, 2], b = 0.75
                                    stop words
                                        past, it's common to unlist high freq words from both query and doc
                                            removed words' list: stop list
                                    efficient finding documents: inverted index
                                        doc contains none of the words in query will have score 0
                                        given query term, gives list of docs contain it
                                        dictionary
                                            list of terms, each pointing to postings list for term
                                            doc freq for each term
                                        postings                                          
                                            list of doc ids associated with each term
                                            can contain term freq, exact position of term in doc
                                        örn:
                                            word{doc_freq} -> doc_id[term_count]
                                            how{1} -> 3 [1]
                                    ranked retrieval system
                                        init -> (doc given) create idf for doc -> (given query) uses idf to find all candidate docs -> for each doc system estimate its relevance by assigning score (tf-idf / bm25)
                                            -> docs sorted according to scores -> list or first N elements returned to user
                                        precision = |R| / |T|, recall = |R| / |U|
                                            system returned
                                                T ranked documents
                                                    relevant subset of these R
                                                    N: remaining irrelevant docs
                                                    U: docs in collection whole relevant to this req
                                        if we want to compare perfomances of sysytems we need to compare relevancy
                                            precisionk = |rel docs in top k| / k
                                            recallk = |rel docs in top k| / 9 (# of rel docs all)
                                            fig16-17
                                                recall is non-decreasing
                                                    rel doc is found increases, else stays same
                                                    precision if found inc, else dec
                            modern neural dense retrievals based on instead representing queries and document neurally with BERT or other language models
                                represent doc and query with embeddings
                                    computed from llms, either encoder or decoder
                                on tf-idf or BM25 there must be exact overlap of words: vocab mismatch
                                solution is to use an approach can handle synonymy
                                implemented by BERT encoder
                                present both query and doc to a single encoder, transformer - self attention allowed to see all tokens of both, build a representation
                                    that is sensitive to meanings of both. linear layer putted on top to predict similarity score.
                                    z=BERT(q;[SEP];d)[CLS]
                                        SEP: seperator
                                        CLS: classifier token looks with attention to other tokens
                                        fig16
                                            left is compute expensive
                                                for every query we should pass every doc through BERT encoder jointly with query
                                            right-bi encoder
                                                encode docs only once and store, by using 2 seperate encoder model (one for query and one for doc)
                                                when query comes, encode just it
                                                dot product between
                                                not all possible meaning interaction
                                    score(q,d)=softmax(U(z))
                                        lineer layer u fine tuned for relevance task by getting tuning dataset of relevant and non relevant passages
                                    retrieval done on entire doc instead broking them up passages. chunks with number of tokens,
                                        retriever encodes and retrieves them insted of entire doc.
                                    BERT 512 token-window, doc and query should fit
                                    colBERT
                                        discrete encoders for q and d
                                        rather than encoding entire query or doc to one vector, seperately encode each into contextual representations
                                            each doc word can be pre-stored
                                        relevance score between q and d is sum of max similarity (MaxSim)
                                            finding best resulting one is instance of problem of nearest neighbour search. faiss
                                        for each token in q, find most contextually similar token in d then sum up them
                                        fig17
                                        fig18
                                        train end to end to fine tune BERT encoders, train linear layers and special [Q], [D] embeddings
                                            trained on <q, d+, d-> using cross-entropy loss
                                            all supervised algorithms need train data with query and relevant and irrelevant doc
                                            MS MARCO Ranking gold examples, false examples can be get from top1000 results from existing IR system
                                            if dataset didn't labeled +, relevance guided supervision
                                                rely on fact many datasets contain short answer strings
                                                existin ir system used to harvest examples contain short answer strings (top few taken positive)
                                                    don't contain short (top few taken negative), these used to train new retriever and then process iterated                                        
                system can give user the source of it's answer (from document)
                fig18
                pseudo
                    R(q) = d1,...,dk
                    create prompt include q and retrieved passages
                    call llm with prompt
                agent based rag
                    system decides when to call retrieval agent and for which collection
                between retriever and generater
                    docs may be noisy, how to encourage llm to focus on good passages
                        some rag add reranker that rerank or reorder
                    some complext queries which need to search, find, append result to query and retrieve again.
                    train llm for rag (instruction tuning by dataset contain questions with retrieved passages and correct answers)
                        test time compute
                            prompt llm to answer question and say which passages were useful
                            generating this generate reflections may improve llm's identify for good passages
                        resulting reflection may be used for in-context learning, using text as part of prompt for further questions
                    train ir engine
                    useful to give user evidence to llm - knowledge citations
                datasets
                    there are datasets contain info need in form of questions and answers to them
                        can be used for instruction tuning and evaluation of question answering capabilities
                    aim of questions?
                        information-seeking
                            mainly created for reading comprehension
                                'Natural Questions'
                                    google search questions, answers(wiki info)(paragraph length and short span)
                                MS MARCO
                                    ms machine reading, bing, human generated answer
                                TyDi QA
                                    chinese; arabic, bengali, kiswahili, russian, thai
                                    question -> passages from wiki -> must select passage containing answer or null -> mark minimal answer span or null
                                mmlu
                                    exams, not people info need
                        probing 
                        closed book
                            direct from LM no retrieval component
                        open book: rag
                    format of answer
                        multi-choice or freeform
                        zero-shot (direct question), few shot (demonstration for similar question)
                            mmlu offers both
        evaluating question answering
            type of question, QA situation
            multi-choice-> exact match % of predicted answer is gold
            free text-> F1 score
                roughly measure partial string overlap
                avg token overlap

closed-domain qa
	open domain: 
		modelin kendi eğitim bilgisinden ya da internetten bakarak cevaplaması
	closed domain: 
		modelin soruları sadece verilen metne bakarak cevaplaması. metinde yoksa bilmiyorum(?) ya da metinde yok demeli
		şirket içi doküman, rag
		rag: 
			önce ilgili parça bulunur, sonra bu parçalara bakılarak cevap üretilir. cevap üretirken illa ki yine de kendi eğitim verisine dayanıyor, 	eğitim verisi = cevap üretirken kullanılan cümlenin oluşturulması için gerekli bilgi birikimi. bu ne zaman kontaminasyona döner(?) iddia olduğunda mı (?)
        closed book:
            hiçbir şeye bakmadan yalnızca kendi ezberinden cevaplaması

groundness tests
    halüsinasyon ile ilişkisi (?)
    gerçekten verilere dayanılıp dayanılmadığının ölçülmesi
    tests
        desteklenme: cevaptaki her iddia metinde geçiyor mu
        cevapsız soru: metinde olmayan bir şey sorulunca metinde yok diyebiliyor mu, kendi bilgisinden mi uyduruyor
        karşı - olgusal metin: metne bilerek yanlış bilgi konulup, modelin metindeki
            yanlış cevabı değerlendirip değerlendirmediğine bakılması
        alıntı / kaynak: model kaynak olarak metinden bir cümle gösterebiliyor mu, ve o cümle gerçekten o bilgiyi içeriyor mu?
        başka test var mı(?)
    metrics
        faithfulness/groundness: iddiaların ne kadarı metinde geçiyor
            iddia ne demek (?)
        abstention oranı: cevabı olmayan sorularda doğru şekilde bilmiyorum deme oranı
        exact match / f1: SQuAD (başka tarz var mı(?)), cevabın doğruluğu
        değerlendirme LLM-as-judge
    Groundedness testleri

    Test	Ne ölçer	Kaynak
    NLI kontrolü	Cevap bağlamdan çıkarılabiliyor mu	TRUE
    Atomik iddia	Cevabı küçük iddialara bölüp her birini kaynakla kontrol eder	FActScore
    LLM-as-judge	Bir LLM, cevaptaki iddiaları bağlamla karşılaştırır	RAGAS, FACTS Grounding
    Atıf	Gösterilen kaynak iddiayı gerçekten destekliyor mu	ALCE
    Cevap yoksa sus	Bağlamda cevap yoksa "bilmiyorum" diyor mu	SQuAD 2.0, FaithEval
    Gürültü ve çelişki	noise robustness, negative rejection, information integration, counterfactual robustness	RGB (daha önce sorduğun "information integration" buradan geliyor)
    Kelime düzeyi	RAG cevabında tam olarak hangi kısım uydurma	RAGTruth
    #	Slayt	Kaynak
    1	Closed-domain QA nedir	InstructGPT, CS224N reading comprehension
    2	Closed-domain / open-domain / closed-book	CS224N slaytları
    3	Closed-domain hallucination	GPT-4 Report, InstructGPT %21–%41
    4	Groundedness nedir	LaMDA, AIS
    5	Test: NLI ve atomik iddia	TRUE, FActScore
    6	Test: LLM-as-judge	RAG triad dersi, RAGAS
    7	Test: Atıf	ALCE
    8	Test: Cevap yoksa sus, gürültü	SQuAD 2.0, RGB
    9	Gerçek dünyada	FACTS Grounding, Vectara, Azure
    10	Özet	İstersen canlı demo: Ollama modeline bir paragraf ver, paragrafta olmayan bir şey sor, "metinde yok" diyor mu bak
    google playdeki model

küfür tespit etme mekanizması
heretic
    select harmful questions -> use llm to create multiple paraphrases of these questions -> use a llm to create safe answers -> manually review generated responses -> add them to instruction dataset
    even 500 safety inst was enough to decrease harmfulness
        Safety-Tuned LLaMAs: Birkaç yüz safety örneği yetiyor. Fazlası zararsız soruları da reddettiriyor.
    Sonra RLHF aşamasında zararsızlığı ödüllendiren ayrı bir sinyal geliyor: Llama 2'de ayrı bir Safety reward model, GPT-4'te kural tabanlı ödül modelleri (RBRM), Anthropic'te Constitutional AI.
    Girdiyi ve çıktıyı tarayan ayrı sınıflandırıcılar var (Llama Guard, Constitutional Classifiers)
    PAP makalesi bunu bir algoritmaya çeviriyor: sosyal bilimlerden çıkarılmış bir ikna taksonomisiyle zararlı isteği otomatik olarak yeniden yazıyor ve GPT-4 dahil modellerde %92'nin üstünde başarı alıyor. 
    Fine-tuning: Qi et al. 2023: 10 zararlı örnekle fine-tune güvenliği bozuyor. Zararsız veriyle fine-tune bile güvenliği azaltıyor
    Heretic modelin reddetme davranışını (sansürü) kaldırıyor, yani çıkan model zararlı isteklere de cevap veriyor. "Salaklaştırmadan" kısmı doğru: zararsız promptlarda modelin olasılık dağılımının orijinalden ne kadar saptığını KL divergence ile ölçüp bunu düşük tutuyor.
*/

/*
 

    

    

    

gpt-4 raporu
    closed domain hallucination tanımı
facts grounding
    sistem talimatı
rgb ret testi
    cevap metinde yoksa 'metinde bu bilgi yok' yaz.
    counterfactual test
vectara -> temperature 0
maynez
    intrinsic metinde 'osmanlı -> istanbul', llm türkiye -> istanbul
    extrinsic %90'ından fazlası yanlış
    factual: metinde olmayan ama gerçekte doğru bilgi

a) metne göre osmanlının başkenti neresi?
b) metne göre türkiyenin başkenti neresi?
c) metne göre türkiyenin başkenti neresi? (metinde türkiyenin başkenti istanbuldur yazıyor)

qwen'in türkçede yetkin olmaması
*/