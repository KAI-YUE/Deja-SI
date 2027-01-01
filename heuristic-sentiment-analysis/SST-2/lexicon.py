"""Words and set phrases that carry sentiment in film reviews, written by hand (by an LLM agent).

+2 strong praise, +1 praise, -1 criticism, -2 strong criticism. Words in ZERO look like sentiment words
to the suffix rules in rules.py but are not.
"""

STRONG_PRAISE = """
absorbing affecting amazing astonishing awesome beautiful beautifully best bravo breathtaking
brilliant brilliantly captivating charming classic compelling crowd-pleaser crowd-pleasing dazzling
delicious delight delightful delightfully enchanting engaging engrossing enjoyable entertaining
enthralling excellent exceptional exhilarating exquisite exquisitely extraordinary exuberant
fabulous fantastic fascinating finest flawless funniest gem genius gorgeous gorgeously great
greatest gripping heartwarming hilarious hilariously hypnotic impeccable ingenious inspired
inspiring invigorating irresistible joy joyous knockout lovely luminous magical magnificent
marvelous marvelously masterful masterfully masterly masterpiece matchless mesmerising mesmerizing
moving must-see oscar-worthy outstanding peerless perfect perfectly poignant powerful powerfully
priceless refreshing refreshingly remarkable remarkably resonant riveting satisfying sensational
smart spectacular spellbinding splendid splendidly stirring stunning sublime superb superbly
terrific thrilling timeless touching tour-de-force transcendent treasure treat triumph triumphant
unforgettable uplifting winning witty wonder wonderful wonderfully
""".split()

PRAISE = """
able absorb absorbs accessible accomplished accurately achievement achieves admirable admirably
admiration admire adorable adventurous affection affectionate affirming ageless agreeable alive
ambitious amiable amused amusing aplomb appeal appealing appreciate arresting artful artistic
artistry astringent astute atmospheric attractive audacious authentic authenticity awe balanced balm
beauty bedazzling beguiling believable benign better bewitching bittersweet bliss blissful
blissfully bold bonanza boundless bracing bracingly brainy brave bravery bravura breakthrough breezy
bright brings brio brisk buoyant buoyed calm candid canny captivate captivated captivates captures
careful caring cathartic celebrates celebration celebratory cerebral challenging charisma
charismatic charm charmer charms cheeky cheer cheerful chilling chuckle chuckles cinematic clarity
classics classy clear clever cleverly coherent colorful comfort comforting comic compassion
compassionate confident congratulations consistent convincing convincingly cool coup courage
courageous courageousness crackerjack crackles crackling craft crafted craftsmanship creative
creativity credible crisp crystal cute dandy daring dark-humored dead-on decent deep deeper deeply
deft deftly delectable delicate delicately deliciously delivers depth deserves deserving detailed
dignified dignity discipline discover discovers discovery displays distinctive distinguished
diversion diverting divine dreamlike droll dynamic earnest ebullient economical ecstatic edgy
edifying effective effectively effervescent effortless effortlessly electric electrifying elegance
elegant elegantly elegiac eloquent eloquently emotional emotionally emotive empathy endear endearing
endearingly energetic energy engages engagingly enigmatic enjoy enjoyably enjoyed enjoys enlighten
enlightening enlightens enlivened ennobling enough enriched enriches enriching entertain entertained
entertainment entertains enthralls enthusiasm enthusiastic enticing entrance entrancing enveloping
erotic essential esteemed evocation evocative exalted exceedingly exceeds excel excels excited
excitement exciting exemplary exhilarates exhilaration exotic expert expertly explores expressive
exuberance eye-catching eye-opening eye-popping faithful faithfully fascinate fascinates fast-paced
fearless feast feel-good feisty felicitous fetching fine finely finesse first-class first-rate flair
flavorful flourish flourishes fluid fresh freshness friendly frisky frothy fulfilling fun funnier
funny galvanizing gentle gently genuine genuinely giddy gifted gladden glee gleeful gleefully
glorious glow glowing good goofy grace graceful gracefully gradually-builds grandeur grateful
gratifying grit gritty grown-up gusto guts gutsier gutsy happily happiness happy hard-hitting
harmonious harrowing haunting haunts heady heart heart-warming heartbreaking heartening heartfelt
heavenly helluva heroic high-octane high-spirited hip honest honestly honesty honorable honored
honors hoot hope hopeful human humane humanity humanizes humor humorous hypnotically idyllic
illuminated illuminates illuminating imagination imaginative immediacy immersive impact important
impressed impresses impressive impressively improved improvement incandescent incisive incredibly
indelible indispensable ineffable infectious informative inimitable innovative insight insightful
insights inspiration inspires instructive integrity intellectual intelligence intelligent
intelligently intelligible intense intensity intimacy intimate intoxicating intricate intrigue
intriguing invention inventive inventiveness invites involving jaunty jaw-dropping jewel jolly jolts
joyful joyously joyride jubilant juicy keen keenly kind kinetic knack kudos landmark laudable
laugh-out-loud laughs laughter lavish layered lean legendary liberating light-hearted likable
likeable lilting liveliest lively love loveable loved loves loving lovingly loyal lucid luminosity
luscious lush lustrous lyrical lyricism magic magnetic majestic manages marvel masterclass masters
masterwork masterworks mastery mature maturity meaningful memorable merit merits merriment merry
mesmerize mesmerizes meticulous meticulously mild-mannered miracle mirth mirthful mischievous
modestly momentous monumental moral mouth-watering moved multi-layered multifaceted mysterious
nail-biting naturalistic neat nice nicely nifty nimble noble nostalgic notable nourishing novel
nuance nuanced nuances nurturing observant offbeat oomph optimism optimistic opulent original
originality outrageous outrageously overcome overcomes painterly panache passion passionate patient
peace penetrating perceptive perceptively perfection personable persuasive phenomenal piquant
pizzazz plausible playful playfully pleasant pleasantly pleasing pleasurable pleasure pleasures
plenty plucky plum poetic poetry poignancy poignantly poise polished potency potent praise praises
praiseworthy precious precise precision pride primo pristine prodigious profound profoundly
propulsive proud provocative provokes punchy quirky quotable radiant raptly rapture rapturous rare
raucous ravishing raw reasonably recommend recommendation recommended refreshes reinvigorates
relevant relish relishes resonance resonate resonates respect respectable resplendent revealing
revel revelation revelatory revels reverent reward rewarding rewards rhapsodic rich richer richest
richly richness rings rip-roaring ripe roaring robust rock-solid rollicking romantic romp rousing
rousingly sagacious sage salute sassy satisfaction satisfies satisfyingly savor savored savory savvy
scarier scathing scintillating seamless seamlessly seductive seductively selfless sensitive
sensitively sensitivity sensual sensuality sensuous serene serenity serious sexy sharp sharper
sharply shimmering shine shines shining significant sincere sincerely sincerity sizzling skill
skilled skillful skillfully sleek slick sly smarter smartly smile smiles smooth soar soars solace
solid solidly sophisticated soul soulful sparkle sparkles sparkling spellbound spirit spirited
splashy splendor spontaneity sprightly sprinkled spry stands-out stately steadfast stellar sterling
stimulates stimulating stirringly strength strengths striking strikingly strong stronger strongest
strongly stupendous stylish stylishly suave sublimely subtle subtlety subtly succeed succeeds
success successful successfully sumptuous sunny supple sure-footed sure-handed surefire surpass
surpasses surprises surprising surprisingly suspense suspenseful sustains swashbuckling sweeping
sweet sweeter sweetness swell swift swooning sympathetic sympathy talent talented tantalizing
tasteful tasty taut tautly tenacious tender tenderly tenderness tense tension terrifically
terrifying textured thought-provoking thoughtful thoughtfully thrill thrills tickles tight tightly
timely tingling titillating top-notch tops touches touchingly trailblazing tranquil transcends
treasured tremendous tribute triumphs true truly trust truth truthful twisted unabashed unaffected
unblinking uncanny uncompromising undeniable understated understatedly unerring unerringly
unexpected unexpectedly unflinching unforced unique universal unmissable unparalleled unpretentious
unrivaled unusual upbeat uplift uproarious uproariously valiant valuable velvety venerable verve
vibrance vibrant vigor vigorous vindicated virtuosity virtuoso virtuous visceral visionary vital
vitality vivacious vivid vividly warm warm-hearted warmth watchable welcome well well-acted
well-crafted well-directed well-made well-paced well-written whimsical wholesome wild wildly win
winner wins winsome wisdom wise wisely wistful wit won wonderment wonders wondrous wondrously worth
worthwhile worthy wow wowed wows wry wryly yarn yes zany zeal zest zestful zesty zing zinger zingers
zippy zips
""".split()

ZERO = """
adult clean countless display dissolve distance eager easy epic essentially fan fans harmless hot
kick less mildly minor morally mystery nevertheless nonetheless odd otherwise overall overlooked
oversized pure regardless relentless relentlessly restless stunningly surprise uncle universe unless
unusually
""".split()

CRITICISM = """
absurd absurdities absurdly abuse aimless aimlessly alas alienate alienating alienation anemic
arbitrary arduous arid artificial artificiality artsy-fartsy assault autopilot avoid awfully awry
baffled baffling banality bankrupt barely bastardization befuddled belabored bestial bitter bizarre
blah blank bleak bleed bloated blood-soaked bloodless blunder blunders bluster bogged bogs bogus
bombastic bother bottom bruising bungled bungling butchered butterfingered cacophony calculated
cardboard cardboard-thin careless caricature caricatures cartoonish catastrophic chaos chaotic
charmless cheap cheapened cheapens choppy chore cliche cliches cliché clichés cloying clueless
clutter cluttered coarse cobbled cold collapses complain condescending condescension confounding
confused confusing confusion contemptible contradictory contrivance contrivances contrivedly
conventional convoluted cop-out copout copy copycat corny cramps crass creaky crude cruel cruelty
crummy cumbersome cutesy cynical damage damaged dated dead debacle debased defeated deficient
deficit deflated degenerates degraded degrading demeaning demented depraved depressing depressingly
derails desperate desperately despicable desultory detached detract detractors detracts devoid
dimensionless diminishing dimwitted dingy directionless disagreeable disappear disappointed
disconnected discordant disengaged disgrace disgust dishonest dishwater disingenuous disinterest
disjointed dislikable dislike dismay dismissed disorienting dispiriting displeasure disposable
disservice distasteful distracted distracting ditch doa doofus dopey dopiness dour doze drab drag
dragged drags drawn-out dreariness dribble drivel drones droning drown drowns dry dubbed dubious
dullard dullest dullness dumbest dunce effortful egotistical egregious elementary emaciated emptily
emptiness endless endlessly enervating engulfed ennui exasperating excess excessive excessively
excruciate excuse exhausted exhausting exhaustingly exploit exploitation exploitative exploitive
exploits extraneous eyesore facile failure-ridden fake fakery falls false falter falters far-fetched
farcical fatal fatally fatigue faux feckless feeble filler fizzles flab flabby flaccid flailing
flails flatly flatness flaw flaws flimsy flop floppy flounces flounder flounders fluff foolish
foolishness forced forgettably forgot formula foul frantic freakish frenzied fruitless frustrated
frustrating frustratingly frustration fussy futile garbled garish gawky generic ghoulish gimmick
gimmicks gimmicky glacial glib gloomy glum goo goop gory grandiose grating gratingly gratuitous grim
grossly grotesque gruel gruesome guff gunk gutless hack hackery half-assed half-dimensional
halfhearted hammy hampered handicap haphazard harm harsh hastily hate hated hates headache heartless
hellish hideous hideously hodgepodge hogwash hokey hokum hole holes homogenized hooey hopeless
hopelessly humdrum humorless hypocritical hysterical idiocy idiot idiots idling ignorant ill
ill-advised ill-equipped ill-fitting ill-suited ill-timed illogical imitation imitative immature
impenetrable imperfect impersonal implausibility implausible improbability improbable inability
inaccurate inadequate inadvertently inanity inappropriate inauspicious inauthentic incapable
incessant incomplete inconceivable incongruous inconsequential inconsistent indecipherable
indifference indifference-inducing indifferent indigestible indulgent ineffective ineffectual
ineptitude inert inexplicable infantile inferior inhospitable inhuman insensitive insensitivity
insignificant insincere insomnia-curing insubstantial insufficiently insulted insults interminable
intolerable intrusive irksome irredeemably irrelevancy irrelevant irreparably irresponsible
irritates irritatingly jaded jarring jerky jumble jumbled junky juvenile kitsch kitschy labored
laborious lack lackadaisical lacking lacks lagging lags lapses lard lazily laziness lecherous
letdown letdowns lethargic lifelessly limited limp limping literal-minded loathing loose-ends loser
losers loses loss lost loud lowbrow lowest ludicrously lugubrious lumbering lumpy lunkheaded
maddening maddeningly malaise malarkey mangled mangles manipulation manipulative manufactured marred
masochistic masquerading massacre maudlin mawkish meager mean mean-spirited meandered meandering
meanders meaningless meaninglessness mechanical melodrama melodramatic merely middling mindlessly
mired mirthless misanthropic misanthropy misbegotten miscalculation miscast misconceived
misconstrued misery mishandled mishmash misogynistic misogyny misplaced miss missed misses missing
mistake mistakes mocking monotone monotony moot mope mopey morass moribund morose muddle muddy
mundane mundanely murky mush mushy nag naive narcissistic nasty nauseatingly nauseous needlessly
negative neglected negligible neither nightmare nonexistent nonsensically nothing nuisance numb
numbingly numbness objectionable obligatory oblivious obscenely obscure obvious odious off-putting
offend offends offense oh-so-familiar one-dimensional one-note opaque oppressive ordeal ornery
outdated over-the-top overacted overacting overbaked overbearing overblown overcooked overdone
overexposed overextended overload overlong overly overplayed overproduced overproduction overripe
oversimplified overstated overstays overused overwritten overwrought pain paint-by-numbers pale
paltry pandering pap paper-thin passable patronizing perfunctory perplexing perverse pile pitfalls
pitiable pitiful pitifully pity plague plagued plagues plain plastic plotless pompous ponderous
portentous prattle preachy predictability predictable predictably prefab preordained pretense
pretension pretensions pretentiously problem problematic problems profane prosaic pseudo
pseudo-intellectual pseudo-serious puerile pukes pukey quagmire quease queasy questionable quibbles
ragged rambling ramshackle rancid ransacks raunch raunchy recycled redundancy redundant reeks regret
regrettable regrettably regurgitates rehash rehashed rehashes rehashing relegated repetition
repetitious retread revolting revulsion rickety ridicule ridiculously ripoff rote routine rubbish
rudderless rude ruin ruined ruins rushed rut sabotage sabotaged sabotages saccharine sadistic sadly
sag sagging sags sanctimonious sanitized scattershot schizophrenic schlock schlocky schmaltz
schmaltzy screechy scum second-rate seedy self-conscious self-consciously self-important
self-indulgence self-indulgent self-righteous sentimental sentimentality shabby shambles shambling
shame shameless shamelessly shapeless shopworn shortage shortchanged shortchanges shortcomings
shrill sick sickening sillier silliness silly simple-minded simplistic simplistically sink sinking
sinks sketchy skimpy skip slack slapdash slapped slaps sleep sleep-inducing slight slog slop
sloppiness slops slovenly slow slow-moving slowly smarmy smear smug snobbish snoozer snore so-so
sodden sophomoric soporific sorry sour spiritless spotty squandered squandering squanders squirm
staged stagnant stagy staid stalled starving static steaming stereotype stereotyped stereotypes
stereotypical stereotyping stiff stifled stifling stillborn stodgy stolid strained straining strains
strangles stretched struggles stuck stuffy stultifying stumble stumbles stumbling stunt stupefying
stupefyingly substandard suck sucked sucks suffer suffers suffocated suffocates suffocating
sugar-coated sugary sunk superfluous supposed supposedly suspenseless swill synthetic syrup syrupy
tacky tawdry tepid terribly thankless thick-headed thin thinly thoughtless threadbare
thrown-together thud thuds timid tiring toothless torpid tortuous tortuously torture tortured
tortures toxic transparent trashing travesty treacle treacly trifle trifling tripe tritely trouble
trudge tuneless turd turkey twaddle two-dimensional unambitious unamusing unappealing unattractive
unbecoming unbelievable unbelievably uncertain uncertainly uncinematic unclear uncomfortable
uncompelling uncouth underachiever undercut undercuts undermines undernourished underperforms
underwritten undeveloped undigested undisciplined undistinguished undone undramatic uneasy unedited
unendurable unengaging uneven uneventful unexceptional unexciting unfairly unfilmable unfinished
unfocused unformed unfortunate unfortunately ungainly unhappy unholy unimpressive uninformed
uninitiated uninspiredly unintelligible unintentional uninventive unlaughable unlikable unlikeable
unlovable unmotivated unnatural unnecessarily unoriginality unpersuasive unpleasantness unpolished
unrealistic unrealized unrelenting unresolved unrewarding unruly unsalvageable unsatisfied unseemly
unsettled unsophisticated unsubtle unsuccessful unsuccessfully unsurprising unsuspenseful untalented
untidy unwelcome unwieldy unwise unworthy vacuous vague vaguely vain vanity vexing vicious vile
violent void vomit vulgar wallow wallows wan wannabe washed-out washout watered-down wayward weakly
weakness weaknesses wearisome weary wheezing whimper whine whining whiny wince wither withered
witless witlessness wobbly woe wooden worn worn-out wreck wreckage wrecked wrong wrongheaded
yawn-inducing yawning yawns yuck yucky zero zzzzzzzzz
""".split()

STRONG_CRITICISM = """
abysmal amateurish annoying appalling appallingly atrocious awful awkward bad badly banal bland bomb
bore bored boredom boring botched brainless catastrophe cheesy clichéd clumsily clumsy clunker
clunky contrived crap crappy cringe-inducing deadly derivative dire disappointing disappointingly
disappointment disappoints disaster disastrous disgusting dismal dreadful dreary dreck dud dull dumb
dumbed-down embarrassing embarrassingly embarrassment empty excruciating excruciatingly execrable
failed failing fails failure fiasco flat flawed forgettable formulaic garbage ghastly god-awful
gross hackneyed half-baked half-hearted heavy-handed hollow horrendous horrible horribly horrid
idiotic ill-conceived imbecilic inane incoherent incompetent incomprehensible inept ineptly insipid
insufferable insult insulting irritating joyless junk lackluster lame lamest laughable laughably
lazy leaden lifeless listless loathsome lousy ludicrous mediocre mediocrity mess messy mindless
miserable miserably misfire misguided monotonous moronic muddled nauseating nonsense nonsensical
numbing obnoxious offensive painful painfully pathetic pedestrian plodding pointless poor poorly
preposterous pretentious putrid repellent repetitive repugnant repulsive ridiculous rotten sappy
senseless shallow shoddy sloppy sluggish snooze soggy soulless stale sterile stilted stinker stinks
stupid stupidity stupidly superficial tasteless tedious tediously tedium terrible tired tiresome
trash trashy trite trivial turgid ugly unbearable unbearably unconvincing underdeveloped
underwhelming unfulfilling unfunny unimaginative uninspired uninspiring unintentionally
uninteresting uninvolving unnecessary unoriginal unpleasant unremarkable unsatisfying unwatchable
useless vapid waste wasted wasteful wastes weak weakest woeful worse worst worthless wretched yawn
yawner
""".split()

WORDS = {w: v for v, ws in ((2, STRONG_PRAISE), (1, PRAISE), (0, ZERO), (-1, CRITICISM), (-2, STRONG_CRITICISM))
         for w in ws}

# Words that weaken or reverse what follows.
NEGATORS = set("""
not n't no never neither nor without hardly barely scarcely nothing nobody none cannot rarely seldom
least lack lacks lacking fails fail failed failing instead isn't doesn't devoid minus stop free
""".split())

GOOD_PHRASES = [
    r"\b(must|should) (not|n't) be missed\b",
    r"\bnot to be missed\b",
    r"\bworth (seeing|watching|the|a look|your|it|checking|catching|every)\b",
    r"\bmust[- ]see\b",
    r"\b(ca|can|could) ?(n't|not) help\b",
    r"\bnever (dull|boring|bores|lets up|fails|loses|less than)\b",
    r"\bnothing (less than|short of)\b",
    r"\bone of the (best|most|finest|funniest|greatest|smartest|better|year)\b",
    r"\b(best|finest) .{0,25}(of the year|in years|in a long time|ever)\b",
    r"\bmore than (a|just|enough|competent|makes)\b",
    r"\bstays? with you\b",
    r"\bedge of (your|their) seats?\b",
    r"\bkeeps? you\b",
    r"\bholds? (you|your|our|its|up)\b",
    r"\bpays? off\b",
    r"\bwell worth\b",
    r"\bgood time\b",
    r"\bdoes n't (disappoint|matter)\b",
    r"\bwithout (being|becoming|resorting|ever|falling|sentimentalizing)\b",
    r"\brefus(es|al) to\b",
    r"\blinger",
    r"\bsee it\b",
    r"\bgo see\b",
    r"\bbreath of fresh\b",
    r"\bcomes? (alive|together)\b",
    r"\bget(s)? under your skin\b",
    r"\bif you can\b",
    r"\bso (good|much fun|well)\b",
    r"\brings? true\b",
    r"\bof a kind\b",
    r"\bhigh(est)? (marks|praise|order)\b",
]

BAD_PHRASES = [
    r"\bby no means\b",
    r"\bwaste of\b",
    r"\bfalls? (flat|short|apart|into)\b",
    r"\bcomes? (up|off as) (short|empty)\b",
    r"\bnothing (special|new|more|much|here|but|to)\b",
    r"\bwait (for|until) (the|it|video|dvd|cable)\b",
    r"\bon (video|cable|dvd)\b",
    r"\b(walk|walked|walking) out\b",
    r"\bnot (much|enough|quite|even|very|really|particularly|exactly|as|worth)\b",
    r"\bn't (much|enough|quite|even|very|really|particularly|exactly|work|have|make|add|give|care|know why)\b",
    r"\bneither .* nor\b",
    r"\bless (a|than|about)\b",
    r"\brun(s|ning)? out of\b",
    r"\black of\b",
    r"\bno (sense|real|reason|point|idea|more|matter how|better|there there)\b",
    r"\bas is\b",
    r"\bso (much|many) (bad|better)\b",
    r"\btoo (much|many|long|often|little|few)\b",
    r"\b(better|best) (off|spent|left)\b",
    r"\bstay (home|away)\b",
    r"\bsave (your|yourself)\b",
    r"\bthe (only|worst|sole) (thing|part|good|way|problem|reason)\b",
    r"\bgoes? nowhere\b",
    r"\bmissed opportunity\b",
    r"\b(only|just) (about|another|a|an)\b",
    r"\byet another\b",
    r"\bdirect-to-video\b",
    r"\bat (its|their) (expense|worst)\b",
    r"\bmake(s)? (no|little|you want to|you wish)\b",
    r"\bi (wish|wanted|hate|did n't|do n't|was n't)\b",
    r"\bwish(ed|ing)?\b",
    r"\bhalf as\b",
    r"\bif not\b",
    r"\bat best\b",
    r"\bhow (bad|long|little|not)\b",
    r"\bnever (quite|really|gets|catches|rises|finds|seems|comes|takes|manages|becomes|makes|amounts|achieves|develops)\b",
    r"\bwho (cares|needs)\b",
    r"\bwhy\b",
    r"\binstead of\b",
    r"\bends up\b",
    r"\bwinds up\b",
    r"\bfeels? like\b",
    r"\bseems? (to|like|more)\b",
    r"\bneed(s|ed)? (to|a|more)\b",
    r"\brequires?\b",
    r"\bgets? (lost|old|bogged|stuck|in the way)\b",
    r"\bhard to\b",
    r"\bdifficult to\b",
    r"\bafter (a while|awhile)\b",
    r"\bminutes?\b",
    r"\bhours?\b",
    r"\bmoney\b",
]
