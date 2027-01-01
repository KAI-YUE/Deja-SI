"""Words, emoticons and set phrases that carry sentiment in tweets, written by hand (by an LLM agent)."""

STRONG_PRAISE = """
amazing awesome incredible fantastic wonderful brilliant excellent outstanding perfect phenomenal superb magnificent
fabulous stunning gorgeous beautiful spectacular epic legendary flawless glorious marvelous marvellous terrific sensational
extraordinary unbelievable breathtaking heavenly divine best greatest love loved loves loving lovee loveee adore adored adores
ecstatic thrilled overjoyed elated delighted blessed hilarious obsessed unreal insane lit slay slayed slaying goat dope bomb
masterpiece favorite favourite fave bae goals winning victorious triumph yay yayy yayyy woohoo woo hooray hurray yesss yess
yassss yasss yaass yas xoxo ily ilysm finest mindblowing world-class hyped stoked pumped psyched
""".split()

PRAISE = """
good great nice fine cool sweet fun funny happy glad excited exciting excites enjoy enjoyed enjoying enjoyable enjoys pleased pleasure
pleasant proud pride thank thanks thankful thx thanx ty tysm grateful appreciate appreciated appreciates gratitude welcome
congrats congratulations congratulate congratulating bravo kudos props cheers salute respect respected admire admired inspiring
inspired inspiration inspirational motivated motivation encouraging encouraged hope hopeful hopefully optimistic positive
confident win wins won winner winners victory champion champions celebrate celebrating celebration celebrated party parties
success successful succeed achieve achieved achievement accomplished accomplishment impressive impressed impress talented
talent gifted genius smart clever wise brave courage courageous hero heroes legend legends icon iconic classy classic elegant
charming cute cutie cutest adorable lovely pretty handsome hot sexy attractive beauty stylish fresh delicious tasty yummy yum
tasteful cozy comfy comfortable relaxing relaxed relax chill chillin peace peaceful calm joy joyful joyous smile smiling smiles
laugh laughing laughs laughed lol lmao lmfao haha hahaha hahahaha hehe rofl giggle grin bright sunny sunshine warm better
improved improving improve improvement recommend recommended recommends support supporting supports supportive helpful kind
kindness generous caring friendly friend friends loyal loyalty honest sincere trust trusted faith healthy strong stronger
strength powerful solid dominant dominate dominating clutch beast ace rocks rock rocked rockin killed-it nailed crushed
favorites faves fav favs fan fans hug hugs kiss kisses romantic wow omg whoa magic magical memorable unforgettable
special lucky luck fortunate blessing treat treats gift gifts bonus free-gift reward rewarding worth worthy deserve deserves
deserved popular cheering cheer vibes interesting fascinating intriguing captivating entertaining refreshing smooth safe
secure reliable effective efficient easy awesomeness greatness goodness ready looking-forward forward anticipation eager
birthday bday anniversary bless amen hallelujah paradise dream dreams dreamy swag fire banger bangers gem treasure precious
favorable yes yeah yep yup agree agreed approve approved praised praise praising hail heaven angel sweetheart darling honey
sweetest babe baby beloved dear passionate passion energetic ideal innovative creative sharp spot-on classics superstar star
stars stellar top breakthrough boost boosted gains soars soar surged rally record-breaking unstoppable
""".split()

CRITICISM = """
bad sad sadly upset unhappy disappointed disappointing disappointment disappoint disappoints sorry miss missed missing lonely
alone bored boring bore tired exhausted exhausting sleepy sick ill flu fever headache pain painful hurt hurts hurting injured
injury injuries ache sore cry crying cried cries tears depressed depressing depression stress stressed stressful anxious anxiety
worried worry worries worrying concern concerned concerns scared scary afraid fear fears nervous panic panicking terrified
annoyed annoying annoys irritated irritating frustrating frustrated frustration mad angry anger rage furious pissed hate-to
problem problems issue issues trouble troubles wrong mistake mistakes error errors fail fails failed failing failure lose loses
losing loser losers lost loss losses defeat defeated beaten weak weaker poor poorly worse awkward weird strange creepy gross
ugly nasty dirty smelly stinks stink messy mess broken break-up breakup broke crash crashed crashes crashing damage damaged
destroy destroyed destroying destruction ruin ruined ruins ruining kill killed killing kills killer dead death deaths die died
dies dying murder murdered murderer shot shooting shooter gun attack attacks attacked attacking bomb-threat bombing bombings
bombed explosion terror terrorist terrorists terrorism war wars violence violent victim victims rape raped rapist abuse abused
abusive assault arrested arrest jail prison crime crimes criminal criminals guilty illegal corrupt corruption scandal fraud
scam scams lie lies lied liar liars lying cheat cheated cheating cheater fake false hypocrite hypocrites hypocrisy racist
racism sexist bigot bigots bigotry discrimination hateful offensive offended insult insulting insulted rude disrespect
disrespectful ignorant ignorance stupid stupidity dumb dumbass idiot idiots idiotic moron morons fool fools foolish clueless
pathetic ridiculous absurd nonsense joke bullshit bs crap crappy damn dammit damnit ugh ughh ughhh smh wtf ffs fml meh eww ew
yuck nope unfortunately unfortunate regret regrets regretting blame blamed shame ashamed shameful embarrassing embarrassed
embarrassment humiliating cancelled canceled cancel delay delayed delays late stuck traffic slow expensive overpriced overrated
useless worthless pointless waste wasted wasting unfair unjust unacceptable inappropriate refuse refused refuses reject
rejected denied deny denies ban banned banning boycott protest protests protesting riot riots threat threats threaten
threatened threatening dangerous danger risk crisis disaster tragedy tragic suffer suffering suffered suffers struggle
struggling struggles hard difficult impossible complain complaining complaint complaints criticism criticize criticized slam
slams slammed blast blasts dislike disliked against enemy evil cruel selfish greedy lazy arrogant bitter jealous desperate
hopeless helpless miserable misery gloomy cold rain raining rainy storm freezing snow homework monday exam exams deadline
nightmare drama unable cant-even suspended suspension relegated resign resigned fired layoffs recession debt poverty hungry
starving drunk hangover hungover ignored ignore ignoring betrayed abandoned collapse collapsed falls plunges plunge drops
slump decline declining worried doubt doubts doubtful suspicious controversial controversy
""".split()

STRONG_CRITICISM = """
terrible horrible awful worst hate hated hates hating hatred disgusting disgusted disgust disgrace disgraceful despicable vile
atrocious appalling dreadful horrendous horrific horrifying abysmal garbage trash rubbish shit shitty shite fuck fucked fuckin
fucking fuckers fucker motherfucker bitch bitches bastard bastards asshole assholes cunt cunts dick dickhead prick scum scumbag
devastated devastating heartbroken heartbreaking heartbreak suck sucks sucked sucking unbearable loathe detest sickening
outrageous outrage infuriating genocide massacre slaughter slaughtered evil monster nazi fascist dictator tyrant thug thugs
traitor treason coward cowards cowardly filthy retarded retard douche douchebag screwed bullcrap clusterfuck
""".split()

NEUTRAL_CUES = """
when what where who which whose how anyone anybody does did question questions poll vote update updates schedule scheduled
announces announced announcement report reports reported according via breaking live watch watching read reading today tonight
tomorrow yesterday pm am est et gmt th st nd rd vs preview interview video photo photos news article blog link tickets meeting
conference press statement says said asked told plans launch release released register
""".split()

NEGATORS = """
not no never n't dont don't doesnt doesn't didnt didn't cant can't cannot wont won't wouldnt wouldn't shouldnt shouldn't couldnt
couldn't isnt isn't arent aren't wasnt wasn't werent weren't aint ain't havent haven't hasnt hasn't hadnt hadn't without nobody
none neither nor hardly barely nothing
""".split()

BOOSTERS = "so very really too super extremely totally absolutely completely insanely freaking freakin soo sooo soooo literally truly such most".split()

GOOD_PHRASES = [
    r"ca n't wait|can't wait|cant wait|cannot wait|can not wait|couldn't be happier|could n't be happier",
    r"look(ing)? forward|looking fwd|so ready|bring it on|let 's go+|lets go+|let's go+",
    r"(happy|merry) \S+ ?\S* ?(birthday|bday|day|christmas|anniversary|eid|friday|year)|happy (birthday|bday|friday|sunday|eid)",
    r"(can't|cant|ca n't|couldn't|could n't) (get enough|stop (smiling|laughing|listening|watching))",
    r"(good|great|best) (luck|job|work|news|day|night|morning|time|game|win|stuff|one|ever)|well (done|played|deserved)|way to go",
    r"(made|make|makes) my (day|night|week|year)|dreams? come true|on (point|fire|fleek)|the (bomb|shit|goat|man)\b",
    r"(is|are|was|were|'s|you're|ur) the best|best \S+ ever|(one|some) of (the|my) (best|greatest|fav\w*)",
    r"(shout ?out|big ups|hats off|much love|big thanks|thank you|thanks)( so much| to)?",
    r"\bi('m| am|m) (so |really |very |super )?(happy|excited|glad|proud|pumped|thankful|grateful|blessed|lucky|ready|in love)",
    r"(no|not a|without( a)?) (problem|worries|doubt|regrets)|not (too |so |half )?bad|nothing (better|beats)",
    r"(you|u) (should|must|have to|need to|gotta) (see|watch|check|try|hear|listen|read|come)|do(n't| n't) miss|dont miss|must (see|read|watch)",
    r"good morning|have a (great|good|nice|wonderful|lovely|blessed|safe)|enjoy (your|the)|see (you|u|ya) (all |there|soon|tomorrow|at)",
]

BAD_PHRASES = [
    r"what (a|an) (joke|waste|shame|mess|disgrace|disaster|idiot|loser|pity|load)|waste of (time|money|space)|total (joke|mess|waste)",
    r"(sick|tired|fed up) (and tired )?(of|with)|(had|have had) enough|enough (is enough|already)|give me a break|get over (it|yourself)",
    r"(can't|cant|ca n't|cannot) (believe|stand|sleep|breathe|deal|even|take (it|this|anymore))|(do n't|don't|dont) (care|give a)",
    r"(shut|screw|f\w*ck) (up|off|you|u|this|that|him|her|them|it|the)|go to hell|kiss my|stfu|gtfo|piss(ed|es|ing)? (me )?off",
    r"(should|could|would) (have|of|'ve) (won|been|known|had|stayed|done|never)|(need|needs) to (stop|go|resign|quit|die|shut|leave)",
    r"(wrong|issue|problem|matter) with (you|u|this|people|him|her|them|these|america)|how (dare|can (you|they|anyone))|who (cares|the hell)",
    r"(no|not|isn't|isnt|is n't|aren't|never) (good|fun|funny|happy|fair|cool|right|okay|ok|great|impressed|worth|excited|looking forward)",
    r"(makes?|making) me (sick|sad|mad|angry|cry|cringe|want to|wanna)|break(s|ing)? my heart|(i )?feel(s|ing)? (like (shit|crap)|bad|sick|sad|awful|terrible)",
    r"(the )?worst \S+|worse than|even worse|not even|no (one|body) (cares|likes|wants)|nobody (cares|likes|wants)",
    r"(have|has|had|got|gotta|having) to (work|go to (school|work|class)|wake|get up|study|be up)|(back|off) to (work|school) (tomorrow|on monday)",
    r"(why|how come) (do|does|did|is|are|am|can't|cant|ca n't|would|must|do n't|don't)|what the (hell|fuck|heck)|are you (kidding|serious)",
    r"(rest in peace|\br\.?i\.?p\b)|(lost|lose|losing) (to|my|the|all|faith|respect)|(get|gets|got|getting) (worse|beat|destroyed|killed|fired|sick)",
    r"(will|gonna|going to|could|may|might) (kill|destroy|ruin|lose|fail|die|be the death)|(people|women|children|civilians|kids) (are |were )?(dying|killed|dead)",
]
